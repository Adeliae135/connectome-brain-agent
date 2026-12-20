"""Continuous experience -> sleep -> replay -> evolution lifecycle runtime.

This orchestration layer uses caller-supplied agent inputs and measured
prediction error. Structural and parameter evolution adapters are injected.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Optional, Protocol, Tuple

import torch

from core.neural_state import AstrocyteState, CortexState, HippocampalMemoryState, RouterState
from core.sleep_runtime import (
    EpisodicTensorTrace,
    HippocampalEpisodicReplayBuffer,
    HippocampalReplayReport,
    HippocampalToCorticalConsolidator,
    SleepPressureConfig,
    SleepPressureController,
    SleepPressureState,
    SleepSignals,
    SleepStage,
    SleepStageManager,
    SleepStageSegment,
    SleepStageState,
)
from runtime.persistence import RuntimeCheckpointStore
from runtime.session import BrainSessionState


class StructuralEvolutionProtocol(Protocol):
    def step(self, cortex, cortex_state: CortexState, recent_surprise: float,
             optimizer=None, *, pruning_stream_index: Optional[int] = None): ...


class ParameterEvolutionProtocol(Protocol):
    model: torch.nn.Module
    def step(self): ...


@dataclass(frozen=True)
class BrainLifecycleConfig:
    replay_capacity: int = 512
    replay_limit: int = 32
    sleep_interval_steps: int = 300
    sleep_pressure: SleepPressureConfig = SleepPressureConfig()
    sleep_segments: Tuple[SleepStageSegment, ...] = (
        SleepStageSegment(SleepStage.NREM_SLOW_WAVE, 1),
        SleepStageSegment(SleepStage.NREM_SPINDLE, 1),
        SleepStageSegment(SleepStage.REM, 1),
    )
    evolve_after_sleep: bool = True
    cortical_consolidation_lr: float = 0.01

    def __post_init__(self) -> None:
        if self.replay_capacity < 1 or self.replay_limit < 0:
            raise ValueError("replay capacity must be positive and replay limit non-negative")
        if self.sleep_interval_steps < 1:
            raise ValueError("sleep_interval_steps must be positive")
        if not self.sleep_segments:
            raise ValueError("at least one sleep stage segment is required")
        if not torch.isfinite(torch.tensor(float(self.cortical_consolidation_lr), dtype=torch.float64)).item() or self.cortical_consolidation_lr < 0:
            raise ValueError("cortical_consolidation_lr must be finite and non-negative")


@dataclass(frozen=True)
class BrainLifecycleStep:
    agent_result: tuple
    sleep_decision: Any
    replay_reports: Tuple[HippocampalReplayReport, ...]
    cortical_consolidation_report: Any = None
    structural_report: Any = None
    evolution_result: Any = None


def _unit_interval(name: str, value: float) -> float:
    try:
        scalar = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"{name} must be a finite scalar") from exc
    if not torch.isfinite(torch.tensor(scalar, dtype=torch.float64)).item():
        raise ValueError(f"{name} must be a finite scalar")
    return min(1.0, max(0.0, scalar))


def _cortex_state_to_mapping(state: Optional[CortexState]):
    if state is None:
        return None
    if not isinstance(state, CortexState):
        raise TypeError("session cortex_state must be a CortexState")
    return {
        "left_router": {"fatigue": state.left_router.fatigue},
        "right_router": {"fatigue": state.right_router.fatigue},
        "astrocyte": {"context": state.astrocyte.context},
        "hippocampus": {"fast_weights": state.hippocampus.fast_weights},
        "cortical_memory_keys": state.cortical_memory_keys,
        "cortical_memory_values": state.cortical_memory_values,
        "cortical_memory_ids": list(state.cortical_memory_ids),
    }


def _cortex_state_from_mapping(value, device: torch.device):
    if value is None or isinstance(value, CortexState):
        return value
    if not isinstance(value, dict):
        raise ValueError("checkpoint cortex state is malformed")
    try:
        return CortexState(
            left_router=RouterState(value["left_router"]["fatigue"].to(device)),
            right_router=RouterState(value["right_router"]["fatigue"].to(device)),
            astrocyte=AstrocyteState(value["astrocyte"]["context"].to(device)),
            hippocampus=HippocampalMemoryState(value["hippocampus"]["fast_weights"].to(device)),
            cortical_memory_keys=(
                None if value.get("cortical_memory_keys") is None
                else value["cortical_memory_keys"].to(device)
            ),
            cortical_memory_values=(
                None if value.get("cortical_memory_values") is None
                else value["cortical_memory_values"].to(device)
            ),
            cortical_memory_ids=tuple(value.get("cortical_memory_ids", ())),
        )
    except (KeyError, AttributeError, TypeError) as exc:
        raise ValueError("checkpoint cortex state is malformed") from exc


class ContinuousBrainLifecycleRuntime:
    """Drive one agent through continuous experience, sleep and evolution.

    No generation limit or quality-based candidate rejection is introduced.
    Structural changes occur after sleep, and parameter evolution advances its
    own candidate parent after every successful evaluation.
    """

    def __init__(
        self,
        agent: torch.nn.Module,
        *,
        session: Optional[BrainSessionState] = None,
        config: BrainLifecycleConfig = BrainLifecycleConfig(),
        replay_buffer: Optional[HippocampalEpisodicReplayBuffer] = None,
        sleep_controller: Optional[SleepPressureController] = None,
        stage_manager: Optional[SleepStageManager] = None,
        cortical_consolidator: Optional[HippocampalToCorticalConsolidator] = None,
        structural_evolution: Optional[StructuralEvolutionProtocol] = None,
        parameter_evolution: Optional[ParameterEvolutionProtocol] = None,
        optimizer_factory=None,
        checkpoint_store: Optional[RuntimeCheckpointStore] = None,
    ) -> None:
        if not isinstance(agent, torch.nn.Module):
            raise TypeError("agent must be a torch.nn.Module")
        if not hasattr(agent, "cortex") or not hasattr(agent.cortex, "hippocampus"):
            raise TypeError("agent must expose cortex.hippocampus")
        if parameter_evolution is not None:
            evolved_model = getattr(parameter_evolution, "model", None)
            if not isinstance(evolved_model, torch.nn.Module):
                raise TypeError("parameter_evolution must expose a torch.nn.Module model")
            agent = evolved_model
        import inspect
        self.agent = agent
        self._agent_step_parameters = frozenset(inspect.signature(self.agent.step).parameters)
        self.session = session or BrainSessionState()
        self.config = config
        self.replay_buffer = replay_buffer or HippocampalEpisodicReplayBuffer(config.replay_capacity)
        if self.replay_buffer.capacity != config.replay_capacity:
            raise ValueError("replay buffer capacity does not match lifecycle config")
        self.sleep_controller = sleep_controller or SleepPressureController(config.sleep_pressure)
        self.stage_manager = stage_manager or SleepStageManager(config.sleep_segments)
        self.cortical_consolidator = cortical_consolidator or HippocampalToCorticalConsolidator(
            config.cortical_consolidation_lr
        )
        self.structural_evolution = structural_evolution
        self.parameter_evolution = parameter_evolution
        if structural_evolution is not None and parameter_evolution is not None:
            for target in getattr(parameter_evolution, "targets", ()):
                parameter_name = getattr(target, "parameter_name", "")
                if ".left_experts." in parameter_name or ".right_experts." in parameter_name:
                    raise ValueError(
                        "parameter genes cannot target indexed expert collections while "
                        "structural pruning is enabled; pruning changes ModuleList indices"
                    )
        self.optimizer_factory = optimizer_factory
        self.checkpoint_store = checkpoint_store
        self.sleep_pressure_state = SleepPressureState()
        self.step_index = 0
        self.awake_steps = 0
        self.last_surprise = 0.0

    def _record_experience(self, embedding: torch.Tensor, *, surprise: float,
                           importance: float, conflict: float, provenance: str):
        if not torch.is_tensor(embedding) or embedding.ndim != 2:
            return None
        trace = EpisodicTensorTrace(
            trace_id=f"experience:{self.step_index}",
            embedding=embedding.detach(),
            importance=_unit_interval("importance", importance),
            recency=1.0,
            uncertainty=_unit_interval("surprise", surprise),
            conflict=_unit_interval("conflict", conflict),
            created_step=self.step_index,
            provenance=provenance,
        )
        return self.replay_buffer.add(trace)

    def _sleep_signals(self, surprise: float, conflict: float, urgency: float):
        memory_load = min(1.0, len(self.replay_buffer) / self.config.replay_capacity)
        elapsed = min(1.0, self.awake_steps / self.config.sleep_interval_steps)
        return SleepSignals(
            experience_load=memory_load,
            unconsolidated_memory_load=memory_load,
            prediction_error_load=_unit_interval("surprise", surprise),
            memory_conflict_load=_unit_interval("conflict", conflict),
            elapsed_awake_fraction=elapsed,
            urgency=_unit_interval("urgency", urgency),
        )

    def _run_sleep_cycle(self, replay_limit: int):
        if self.session.cortex_state is None:
            raise RuntimeError("cortex state must exist before sleep replay")
        current = self.stage_manager.start(SleepStageState())
        reports = []
        while True:
            if current.stage in (SleepStage.NREM_SLOW_WAVE, SleepStage.NREM_SPINDLE):
                report = self.replay_buffer.replay(
                    self.agent.cortex.hippocampus,
                    self.session.cortex_state.hippocampus,
                    limit=replay_limit,
                )
                self.session.cortex_state = CortexState(
                    left_router=self.session.cortex_state.left_router,
                    right_router=self.session.cortex_state.right_router,
                    astrocyte=self.session.cortex_state.astrocyte,
                    hippocampus=report.candidate_state,
                    cortical_memory_keys=self.session.cortex_state.cortical_memory_keys,
                    cortical_memory_values=self.session.cortex_state.cortical_memory_values,
                    cortical_memory_ids=self.session.cortex_state.cortical_memory_ids,
                )
                reports.append(report)
            current = self.stage_manager.advance(current.state)
            if current.state.completed_cycles > 0:
                self.stage_manager.finish(current.state)
                break
        replayed_trace_ids = tuple(dict.fromkeys(
            trace_id
            for report in reports
            for trace_id in report.replayed_trace_ids
        ))
        cortical_report = self.cortical_consolidator.consolidate(
            self.agent.cortex.hippocampus,
            self.replay_buffer,
            self.session.cortex_state,
            limit=len(replayed_trace_ids),
            trace_ids=replayed_trace_ids,
        )
        self.session.cortex_state = cortical_report.candidate_state
        self.awake_steps = 0
        return tuple(reports), cortical_report

    def _evolve_after_sleep(self, surprise: float, pruning_stream_index):
        structural_report = None
        evolution_result = None
        optimizer = self.optimizer_factory(self.agent) if self.optimizer_factory else None
        if self.structural_evolution is not None:
            structural_report = self.structural_evolution.step(
                self.agent.cortex,
                self.session.cortex_state,
                surprise,
                optimizer=optimizer,
                pruning_stream_index=pruning_stream_index,
            )
            self.session.cortex_state = structural_report.candidate_state
        if self.config.evolve_after_sleep and self.parameter_evolution is not None:
            evolution_result = self.parameter_evolution.step()
            self.agent = self.parameter_evolution.model
        return structural_report, evolution_result

    def step(
        self,
        *agent_args,
        surprise: float,
        importance: float = 0.5,
        conflict: float = 0.0,
        urgency: float = 0.0,
        provenance: str = "agent.step",
        replay_limit: Optional[int] = None,
        pruning_stream_index: Optional[int] = None,
        **agent_kwargs,
    ) -> BrainLifecycleStep:
        """Run one agent step and automatically schedule sleep/evolution.

        Surprise is supplied externally because the current agent public result
        tuple does not expose its internal prediction-error scalar.
        """
        if "cortex_state" in agent_kwargs or "return_cortex_state" in agent_kwargs:
            raise ValueError("cortex_state and return_cortex_state are lifecycle-managed")
        temporal_inputs = {
            "prev_s": self.session.previous_sensory_state,
            "prev_p": self.session.previous_prediction,
            "ssm_s": self.session.ssm_state,
        }
        for name, value in temporal_inputs.items():
            if name in self._agent_step_parameters:
                agent_kwargs.setdefault(name, value)
        result = self.agent.step(
            *agent_args,
            cortex_state=self.session.cortex_state,
            return_cortex_state=True,
            **agent_kwargs,
        )
        if not isinstance(result, tuple) or len(result) != 7:
            raise ValueError("agent.step must return the seven-field cortex-state result")
        action, next_state, prediction, ssm_state, score, mode, cortex_state = result
        if not isinstance(cortex_state, CortexState):
            raise ValueError("agent.step did not return a CortexState")
        self.session.cortex_state = cortex_state
        self.session.ssm_state = ssm_state
        self.session.previous_prediction = prediction
        self.session.previous_sensory_state = next_state.detach() if torch.is_tensor(next_state) else next_state
        self.session.mark_turn()

        surprise_value = _unit_interval("surprise", surprise)
        self.last_surprise = surprise_value
        self.step_index += 1
        self.awake_steps += 1
        self._record_experience(
            next_state,
            surprise=surprise_value,
            importance=importance,
            conflict=conflict,
            provenance=provenance,
        )
        decision, self.sleep_pressure_state = self.sleep_controller.step(
            self._sleep_signals(surprise_value, conflict, urgency),
            self.sleep_pressure_state,
            self.step_index,
        )
        reports = ()
        cortical_report = None
        structural_report = None
        evolution_result = None
        if decision.should_sleep:
            limit = self.config.replay_limit if replay_limit is None else replay_limit
            if isinstance(limit, bool) or not isinstance(limit, int) or limit < 0:
                raise ValueError("replay_limit must be a non-negative integer")
            reports, cortical_report = self._run_sleep_cycle(limit)
            structural_report, evolution_result = self._evolve_after_sleep(
                surprise_value, pruning_stream_index
            )
        return BrainLifecycleStep(
            agent_result=(action, next_state, prediction, ssm_state, score, mode, self.session.cortex_state),
            sleep_decision=decision,
            replay_reports=reports,
            cortical_consolidation_report=cortical_report,
            structural_report=structural_report,
            evolution_result=evolution_result,
        )

    def step_multimodal(
        self,
        *,
        screen_embedding: Optional[torch.Tensor] = None,
        camera_embedding: Optional[torch.Tensor] = None,
        audio_embedding: Optional[torch.Tensor] = None,
        text: Optional[str] = None,
        surprise: float,
        importance: float = 0.5,
        conflict: float = 0.0,
        urgency: float = 0.0,
        provenance: str = "multimodal.experience",
        **kwargs,
    ) -> BrainLifecycleStep:
        """Process any non-empty combination of screen, camera, audio and text.

        Sensor embeddings must already be encoded as [batch, hidden] tensors.
        Text is byte-tokenized and processed in sequence by the agent's language
        embedding and oscillatory SSM, then joined with sensory-gated input.
        """
        if text is not None and not isinstance(text, str):
            raise TypeError("text must be a string or None")
        if "modality_mask" in kwargs or "text_token_ids" in kwargs:
            raise ValueError("modality_mask and text_token_ids are managed by step_multimodal")
        supplied = [
            item for item in (screen_embedding, camera_embedding, audio_embedding)
            if item is not None
        ]
        if not supplied and text is None:
            raise ValueError("at least one sensor embedding or text input is required")

        parameter = next(self.agent.parameters())
        reference = supplied[0] if supplied else None
        if reference is not None:
            if not torch.is_tensor(reference) or reference.ndim != 2:
                raise ValueError("sensor embeddings must be [batch, hidden] tensors")
            device, dtype, batch_size = reference.device, reference.dtype, reference.shape[0]
        else:
            device, dtype, batch_size = parameter.device, parameter.dtype, 1

        if batch_size < 1:
            raise ValueError("sensor embedding batch must be non-empty")
        expected = (batch_size, self.agent.cortex.hidden_dim)
        for embedding in supplied:
            if not torch.is_tensor(embedding) or tuple(embedding.shape) != expected:
                raise ValueError(f"all sensor embeddings must have shape {expected}")
            if embedding.device != device or embedding.dtype != dtype:
                raise ValueError("sensor embeddings must share device and dtype")
            if not embedding.is_floating_point():
                raise TypeError("sensor embeddings must be floating point")

        zeros = torch.zeros(expected, device=device, dtype=dtype)
        sensors = (
            zeros if screen_embedding is None else screen_embedding,
            zeros if camera_embedding is None else camera_embedding,
            zeros if audio_embedding is None else audio_embedding,
        )
        has_text = text is not None
        mask = torch.zeros(
            (batch_size, 3), device=device, dtype=torch.bool
        )
        for index, embedding in enumerate(
            (screen_embedding, camera_embedding, audio_embedding)
        ):
            if embedding is not None:
                mask[:, index] = True

        token_ids = None
        if has_text:
            encoded = self.agent.tokenizer.encode(text, add_special_tokens=True)
            token_ids = torch.tensor(
                encoded, device=device, dtype=torch.long
            ).unsqueeze(0).expand(batch_size, -1).contiguous()

        return self.step(
            *sensors,
            surprise=surprise,
            importance=importance,
            conflict=conflict,
            urgency=urgency,
            provenance=provenance,
            modality_mask=mask,
            text_token_ids=token_ids,
            **kwargs,
        )

    def step_text(self, text: str, **kwargs) -> BrainLifecycleStep:
        """Convenience entry point for a text-only experience."""
        return self.step_multimodal(text=text, **kwargs)

    def state_dict(self) -> dict[str, Any]:
        traces = []
        for trace in self.replay_buffer.traces():
            traces.append({
                "trace_id": trace.trace_id,
                "embedding": trace.embedding.tolist(),
                "dtype": str(trace.embedding.dtype).replace("torch.", ""),
                "importance": trace.importance,
                "recency": trace.recency,
                "uncertainty": trace.uncertainty,
                "conflict": trace.conflict,
                "created_step": trace.created_step,
                "provenance": trace.provenance,
                "replay_count": trace.replay_count,
            })
        return {
            "schema_version": 1,
            "step_index": self.step_index,
            "awake_steps": self.awake_steps,
            "last_surprise": self.last_surprise,
            "sleep_pressure_state": asdict(self.sleep_pressure_state),
            "replay_capacity": self.replay_buffer.capacity,
            "traces": traces,
        }

    def load_state_dict(self, payload: dict[str, Any], *, device=None) -> None:
        if not isinstance(payload, dict) or payload.get("schema_version") != 1:
            raise ValueError("unsupported brain lifecycle state schema")
        if payload.get("replay_capacity") != self.replay_buffer.capacity:
            raise ValueError("lifecycle replay capacity does not match configured capacity")
        step_index, awake_steps = payload.get("step_index"), payload.get("awake_steps")
        if (isinstance(step_index, bool) or not isinstance(step_index, int) or step_index < 0
                or isinstance(awake_steps, bool) or not isinstance(awake_steps, int) or awake_steps < 0):
            raise ValueError("invalid lifecycle counters")
        pressure = payload.get("sleep_pressure_state")
        if not isinstance(pressure, dict):
            raise ValueError("missing sleep pressure state")
        restored_pressure = SleepPressureState(**pressure)
        dtype_names = {
            "float16": torch.float16, "float32": torch.float32,
            "float64": torch.float64, "bfloat16": torch.bfloat16,
        }
        target_device = torch.device(device or next(self.agent.parameters()).device)
        restored_traces = []
        for item in payload.get("traces", []):
            dtype = dtype_names.get(item.get("dtype"))
            if dtype is None:
                raise ValueError("unsupported replay trace dtype")
            embedding = torch.tensor(item["embedding"], dtype=dtype, device=target_device)
            restored_traces.append(EpisodicTensorTrace(
                trace_id=item["trace_id"], embedding=embedding,
                importance=float(item["importance"]), recency=float(item["recency"]),
                uncertainty=float(item["uncertainty"]), conflict=float(item["conflict"]),
                created_step=int(item["created_step"]), provenance=str(item["provenance"]),
                replay_count=int(item["replay_count"]),
            ))
        if len(restored_traces) > self.replay_buffer.capacity:
            raise ValueError("checkpoint contains too many replay traces")
        restored_buffer = HippocampalEpisodicReplayBuffer(self.replay_buffer.capacity)
        for trace in restored_traces:
            restored_buffer.add(trace)
        self.replay_buffer = restored_buffer
        self.step_index = step_index
        self.awake_steps = awake_steps
        self.last_surprise = _unit_interval("last_surprise", payload["last_surprise"])
        self.sleep_pressure_state = restored_pressure

    def save_checkpoint(self, *, optimizer=None):
        if self.checkpoint_store is None:
            raise ValueError("checkpoint_store was not configured")
        checkpoint_session = BrainSessionState(
            session_id=self.session.session_id,
            created_at=self.session.created_at,
            last_activity_at=self.session.last_activity_at,
            turn_count=self.session.turn_count,
            previous_sensory_state=self.session.previous_sensory_state,
            previous_prediction=self.session.previous_prediction,
            ssm_state=self.session.ssm_state,
            text_context=self.session.text_context,
            cortex_state=_cortex_state_to_mapping(self.session.cortex_state),
        )
        path = self.checkpoint_store.save(
            self.agent, session=checkpoint_session, optimizer=optimizer,
            metadata={"brain_lifecycle": self.state_dict()},
        )
        if self.parameter_evolution is not None:
            save_evolution = getattr(self.parameter_evolution, "save_evolution_checkpoint", None)
            if callable(save_evolution):
                save_evolution()
        return path

    def restore_checkpoint(self, *, optimizer=None, map_location="cpu", restore_rng=False):
        if self.checkpoint_store is None:
            raise ValueError("checkpoint_store was not configured")
        restored = self.checkpoint_store.load(
            self.agent, optimizer=optimizer, map_location=map_location, restore_rng=restore_rng,
        )
        restored_session = restored.get("session")
        if restored_session is not None:
            restored_session.cortex_state = _cortex_state_from_mapping(
                restored_session.cortex_state, torch.device(map_location)
            )
            self.session = restored_session
        lifecycle_state = (restored.get("metadata") or {}).get("brain_lifecycle")
        if lifecycle_state is None:
            raise ValueError("checkpoint is missing brain lifecycle state")
        self.load_state_dict(lifecycle_state, device=map_location)
        return restored


__all__ = [
    "BrainLifecycleConfig", "BrainLifecycleStep", "ContinuousBrainLifecycleRuntime",
]
