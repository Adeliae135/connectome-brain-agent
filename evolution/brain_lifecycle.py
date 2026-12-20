"""Continuous experience -> sleep -> replay -> evolution lifecycle runtime.

This orchestration layer uses caller-supplied agent inputs and measured
prediction error. Structural and parameter evolution adapters are injected.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Optional, Protocol, Tuple

import torch

from core.neural_state import AstrocyteState, CortexState, HippocampalMemoryState, RouterState
from core.hippocampal_cortical_consolidation import (
    CorticalAssociativeMemoryState,
    CorticalConsolidationReport,
    HippocampalCorticalConsolidator,
)
from core.sleep_runtime import (
    EpisodicTensorTrace,
    HippocampalEpisodicReplayBuffer,
    HippocampalReplayReport,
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

    def __post_init__(self) -> None:
        if self.replay_capacity < 1 or self.replay_limit < 0:
            raise ValueError("replay capacity must be positive and replay limit non-negative")
        if self.sleep_interval_steps < 1:
            raise ValueError("sleep_interval_steps must be positive")
        if not self.sleep_segments:
            raise ValueError("at least one sleep stage segment is required")


@dataclass(frozen=True)
class BrainLifecycleStep:
    agent_result: tuple
    sleep_decision: Any
    replay_reports: Tuple[HippocampalReplayReport, ...]
    structural_report: Any = None
    evolution_result: Any = None
    consolidation_reports: Tuple[CorticalConsolidationReport, ...] = ()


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
        structural_evolution: Optional[StructuralEvolutionProtocol] = None,
        parameter_evolution: Optional[ParameterEvolutionProtocol] = None,
        optimizer_factory=None,
        checkpoint_store: Optional[RuntimeCheckpointStore] = None,
        cortical_consolidator: Optional[HippocampalCorticalConsolidator] = None,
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
        self.agent = agent
        self.session = session or BrainSessionState()
        self.config = config
        self.replay_buffer = replay_buffer or HippocampalEpisodicReplayBuffer(config.replay_capacity)
        if self.replay_buffer.capacity != config.replay_capacity:
            raise ValueError("replay buffer capacity does not match lifecycle config")
        self.sleep_controller = sleep_controller or SleepPressureController(config.sleep_pressure)
        self.stage_manager = stage_manager or SleepStageManager(config.sleep_segments)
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
        self.cortical_consolidator = cortical_consolidator or HippocampalCorticalConsolidator()
        self.cortical_memory_state: Optional[CorticalAssociativeMemoryState] = None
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
        consolidation_reports = []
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
                )
                reports.append(report)
                if report.replayed_trace_ids:
                    replayed_ids = set(report.replayed_trace_ids)
                    replayed_traces = tuple(
                        trace for trace in self.replay_buffer.traces()
                        if trace.trace_id in replayed_ids
                    )
                    if self.cortical_memory_state is None:
                        fast_weights = report.candidate_state.fast_weights
                        self.cortical_memory_state = self.cortical_consolidator.initial_state(
                            fast_weights.shape[0], fast_weights.shape[-1],
                            device=fast_weights.device, dtype=fast_weights.dtype,
                        )
                    consolidation = self.cortical_consolidator.consolidate(
                        self.agent.cortex.hippocampus,
                        report.candidate_state,
                        self.cortical_memory_state,
                        replayed_traces,
                    )
                    self.cortical_memory_state = consolidation.candidate_state
                    consolidation_reports.append(consolidation)
            current = self.stage_manager.advance(current.state)
            if current.state.completed_cycles > 0:
                self.stage_manager.finish(current.state)
                break
        self.awake_steps = 0
        return tuple(reports), tuple(consolidation_reports)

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
        if ("cortex_state" in agent_kwargs or "return_cortex_state" in agent_kwargs
                or "cortical_memory_state" in agent_kwargs):
            raise ValueError("cortex_state, cortical_memory_state and return_cortex_state are lifecycle-managed")
        managed_kwargs = dict(agent_kwargs)
        if (self.cortical_memory_state is not None
                and hasattr(self.agent, "cortical_memory_attention")):
            managed_kwargs["cortical_memory_state"] = self.cortical_memory_state
        result = self.agent.step(
            *agent_args,
            cortex_state=self.session.cortex_state,
            return_cortex_state=True,
            **managed_kwargs,
        )
        if not isinstance(result, tuple) or len(result) != 7:
            raise ValueError("agent.step must return the seven-field cortex-state result")
        action, next_state, prediction, ssm_state, score, mode, cortex_state = result
        if not isinstance(cortex_state, CortexState):
            raise ValueError("agent.step did not return a CortexState")
        self.session.cortex_state = cortex_state
        self.session.ssm_state = ssm_state
        self.session.previous_prediction = prediction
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
        consolidation_reports = ()
        structural_report = None
        evolution_result = None
        if decision.should_sleep:
            limit = self.config.replay_limit if replay_limit is None else replay_limit
            if isinstance(limit, bool) or not isinstance(limit, int) or limit < 0:
                raise ValueError("replay_limit must be a non-negative integer")
            reports, consolidation_reports = self._run_sleep_cycle(limit)
            structural_report, evolution_result = self._evolve_after_sleep(
                surprise_value, pruning_stream_index
            )
        return BrainLifecycleStep(
            agent_result=(action, next_state, prediction, ssm_state, score, mode, cortex_state),
            sleep_decision=decision,
            replay_reports=reports,
            structural_report=structural_report,
            evolution_result=evolution_result,
            consolidation_reports=consolidation_reports,
        )

    def process_text_sequence(self, *args, **kwargs):
        """Run the agent language pathway with persistent cortical memory enabled."""
        if not hasattr(self.agent, "process_text_sequence"):
            raise TypeError("agent does not expose process_text_sequence")
        if "cortical_memory_state" in kwargs:
            raise ValueError("cortical_memory_state is lifecycle-managed")
        if self.cortical_memory_state is not None and hasattr(
            self.agent, "cortical_memory_attention"
        ):
            kwargs["cortical_memory_state"] = self.cortical_memory_state
        return self.agent.process_text_sequence(*args, **kwargs)

    def forward_language_logits(self, *args, **kwargs):
        """Run teacher-forced language processing with cortical memory enabled."""
        if not hasattr(self.agent, "forward_language_logits"):
            raise TypeError("agent does not expose forward_language_logits")
        if "cortical_memory_state" in kwargs:
            raise ValueError("cortical_memory_state is lifecycle-managed")
        if self.cortical_memory_state is not None and hasattr(
            self.agent, "cortical_memory_attention"
        ):
            kwargs["cortical_memory_state"] = self.cortical_memory_state
        return self.agent.forward_language_logits(*args, **kwargs)

    def recall_cortical_memory(self, query: torch.Tensor) -> torch.Tensor:
        """Retrieve an association from the persistent cortical slow-memory state."""
        if self.cortical_memory_state is None:
            raise RuntimeError("cortical memory is empty; a successful NREM replay is required")
        return self.cortical_consolidator.recall(query, self.cortical_memory_state)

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
            "cortical_memory_state": (
                None if self.cortical_memory_state is None
                else self.cortical_memory_state.to_dict()
            ),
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
        cortical_payload = payload.get("cortical_memory_state")
        self.cortical_memory_state = (
            None if cortical_payload is None
            else CorticalAssociativeMemoryState.from_dict(cortical_payload, device=target_device)
        )
        if self.cortical_memory_state is not None:
            expected_shape = (self.session.cortex_state.hippocampus.fast_weights.shape
                              if self.session.cortex_state is not None else None)
            if expected_shape is not None and tuple(self.cortical_memory_state.slow_weights.shape) != tuple(expected_shape):
                raise ValueError("cortical memory checkpoint shape does not match restored hippocampal state")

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
