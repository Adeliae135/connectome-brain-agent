"""Continuous experience -> sleep -> replay -> evolution lifecycle runtime.

This orchestration layer uses caller-supplied agent inputs and measured
prediction error. Structural and parameter evolution adapters are injected.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, replace
from typing import Any, Optional, Protocol, Sequence, Tuple

import copy
import inspect
import time

import torch

from memory.long_term_memory import LongTermMemory
from core.neural_state import AstrocyteState, CortexState, HippocampalMemoryState, RouterState
from core.memory.sleep_runtime import (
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
from core.memory.hippocampal_cortical_consolidation import (
    CorticalAssociativeMemoryState,
    CorticalConsolidationReport,
    HippocampalCorticalConsolidator,
)
from evolution.hippocampal_cortical_transfer import (
    CorticalRepresentationEncoder,
    CorticalTransferExample,
    CorticalTransferReport,
    HippocampalCorticalTransferRunner,
)
from evolution.cortical_candidate_promotion import (
    CorticalCandidatePromoter,
    CorticalPromotionReport,
)
from evolution.sleep_cycle_metrics import SleepCycleMetrics
from runtime.persistence import RuntimeCheckpointStore
from runtime.session import BrainSessionState
from perception.contracts import SensorModality
from perception.sensory_cortex import EncodedSensorySignal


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
    cortical_transfer_report: Optional[CorticalTransferReport] = None
    cortical_promotion_report: Optional[CorticalPromotionReport] = None
    associative_consolidation_report: Optional[CorticalConsolidationReport] = None
    sensory_plasticity_reports: Tuple[Any, ...] = ()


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
        cortical_transfer_runner: Optional[HippocampalCorticalTransferRunner] = None,
        cortical_transfer_optimizer_factory=None,
        cortical_transfer_epochs: int = 1,
        cortical_associative_consolidator: Optional[HippocampalCorticalConsolidator] = None,
        long_term_memory: Optional[LongTermMemory] = None,
        checkpoint_store: Optional[RuntimeCheckpointStore] = None,
        top_down_learning_runtime=None,
        sensory_agent_coordinator=None,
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
        self._agent_step_parameters = frozenset(inspect.signature(self.agent.step).parameters)
        self._agent_step_accepts_kwargs = any(
            parameter.kind is inspect.Parameter.VAR_KEYWORD
            for parameter in inspect.signature(self.agent.step).parameters.values()
        )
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
        if isinstance(cortical_transfer_epochs, bool) or not isinstance(cortical_transfer_epochs, int) or cortical_transfer_epochs < 1:
            raise ValueError("cortical_transfer_epochs must be a positive integer")
        self.cortical_transfer_runner = (
            cortical_transfer_runner or HippocampalCorticalTransferRunner()
        )
        self.cortical_transfer_optimizer_factory = (
            cortical_transfer_optimizer_factory
            or (lambda module: torch.optim.Adam(module.parameters(), lr=1e-3))
        )
        self.cortical_transfer_epochs = cortical_transfer_epochs
        self.cortical_transfer_candidate: Optional[torch.nn.Module] = None
        self.cortical_candidate_training_provenance: set[str] = set()
        self.cortical_candidate_promoter = CorticalCandidatePromoter()
        self.cortical_live_recovery_state: Optional[dict[str, torch.Tensor]] = None
        self.cortical_live_recovery_digest: Optional[str] = None
        self.last_cortical_promotion_report: Optional[CorticalPromotionReport] = None
        self._pending_cortical_promotion = None
        self.cortical_associative_consolidator = (
            cortical_associative_consolidator or HippocampalCorticalConsolidator()
        )
        self.cortical_associative_memory_state: Optional[CorticalAssociativeMemoryState] = None
        if long_term_memory is not None and not isinstance(long_term_memory, LongTermMemory):
            raise TypeError("long_term_memory must be a LongTermMemory instance")
        self.long_term_memory = long_term_memory
        self.checkpoint_store = checkpoint_store
        if top_down_learning_runtime is not None and not (
            callable(getattr(top_down_learning_runtime, "state_dict", None))
            and callable(getattr(top_down_learning_runtime, "load_state_dict", None))
        ):
            raise TypeError("top_down_learning_runtime must expose state_dict and load_state_dict")
        self.top_down_learning_runtime = top_down_learning_runtime
        if sensory_agent_coordinator is not None:
            if getattr(sensory_agent_coordinator, "agent", None) is not self.agent:
                raise ValueError("sensory coordinator must wrap the lifecycle agent")
            if not callable(getattr(sensory_agent_coordinator, "state_dict", None)) or not callable(
                getattr(sensory_agent_coordinator, "load_state_dict", None)
            ):
                raise TypeError("sensory coordinator must expose state_dict and load_state_dict")
            plasticity_runtime = getattr(sensory_agent_coordinator, "plasticity_runtime", None)
            if plasticity_runtime is not None and not (
                callable(getattr(plasticity_runtime, "to_sections", None))
                and callable(getattr(plasticity_runtime, "load_sections", None))
            ):
                raise TypeError("sensory plasticity runtime must support checkpoint sections")
        self.sensory_agent_coordinator = sensory_agent_coordinator
        self.sleep_pressure_state = SleepPressureState()
        self.step_index = 0
        self.awake_steps = 0
        self.last_surprise = 0.0
        self.sleep_cycle_history = SleepCycleMetrics(history_limit=128)

    @property
    def sleep_cycle_metrics(self) -> dict[str, int | float]:
        """Return bounded, checkpoint-backed metrics for completed sleep cycles."""
        return self.sleep_cycle_history.longitudinal_metrics()

    @property
    def cortical_promotion_metrics(self) -> dict[str, float | int]:
        """Return checkpoint-backed longitudinal cortical promotion metrics."""
        return self.cortical_candidate_promoter.longitudinal_metrics()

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
        # Persist the complete episodic trace before placing it in the bounded
        # replay buffer. Buffer eviction therefore never deletes long-term memory.
        if self.long_term_memory is not None:
            self.long_term_memory.store_tensor(
                trace.embedding,
                memory_type="episodic",
                provenance=trace.provenance,
                metadata={
                    "trace_id": trace.trace_id,
                    "created_step": trace.created_step,
                    "importance": trace.importance,
                    "uncertainty": trace.uncertainty,
                    "conflict": trace.conflict,
                    "modality": "agent_state_embedding",
                },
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
                )
                reports.append(report)
            current = self.stage_manager.advance(current.state)
            if current.state.completed_cycles > 0:
                self.stage_manager.finish(current.state)
                break
        self.awake_steps = 0
        return tuple(reports)

    def _consolidate_cortex_after_sleep(self, replay_reports):
        """Transfer replayed hippocampal representations into cortical parameters."""
        self.last_cortical_promotion_report = None
        self._pending_cortical_promotion = None
        replayed_ids = tuple(dict.fromkeys(
            trace_id
            for report in replay_reports
            for trace_id in report.replayed_trace_ids
        ))
        if not replayed_ids:
            return None
        if self.session.cortex_state is None:
            raise RuntimeError("cortex state must exist before cortical transfer")

        traces_by_id = {trace.trace_id: trace for trace in self.replay_buffer.traces()}
        hippocampus = self.agent.cortex.hippocampus
        memory_state = self.session.cortex_state.hippocampus
        parameter = next(self.agent.cortex.parameters())
        examples = []
        for trace_id in replayed_ids:
            trace = traces_by_id.get(trace_id)
            if trace is None:
                continue
            embedding = trace.embedding.to(device=parameter.device, dtype=parameter.dtype)
            examples.append(CorticalTransferExample.from_hippocampus(
                hippocampus, memory_state, embedding, provenance=trace.provenance,
            ))
        if not examples:
            return None

        # Replay learning is isolated in a persistent candidate. The live cortex
        # remains untouched until a separate promotion path has independent
        # evaluation, integrity validation, and a recoverable live checkpoint.
        if self.cortical_transfer_candidate is None:
            self.cortical_transfer_candidate = copy.deepcopy(self.agent.cortex)
        else:
            live_state = self.agent.cortex.state_dict()
            candidate_state = self.cortical_transfer_candidate.state_dict()
            compatible = set(live_state) == set(candidate_state) and all(
                live_state[key].shape == candidate_state[key].shape
                and live_state[key].dtype == candidate_state[key].dtype
                for key in live_state
            )
            if not compatible:
                self.cortical_transfer_candidate = copy.deepcopy(self.agent.cortex)
                self.cortical_candidate_training_provenance.clear()
                self.cortical_live_recovery_state = None
                self.cortical_live_recovery_digest = None
        encoder = CorticalRepresentationEncoder(self.cortical_transfer_candidate)
        optimizer = self.cortical_transfer_optimizer_factory(encoder)
        operation_provenance = (
            f"lifecycle.sleep:{self.step_index}:"
            + ",".join(replayed_ids)
        )
        transfer_report = self.cortical_transfer_runner.consolidate(
            encoder,
            optimizer,
            examples,
            live_model=self.agent.cortex,
            provenance=operation_provenance,
            epochs=self.cortical_transfer_epochs,
        )

        # Traces not used for this replay update form a disjoint holdout. If
        # there is no independent holdout, the candidate remains isolated.
        current_training_provenance = {item.provenance for item in examples}
        self.cortical_candidate_training_provenance.update(current_training_provenance)
        training_provenance = set(self.cortical_candidate_training_provenance)
        holdout_examples = []
        for trace in traces_by_id.values():
            if trace.trace_id in replayed_ids or trace.provenance in training_provenance:
                continue
            if len(holdout_examples) >= self.cortical_candidate_promoter.max_examples:
                break
            embedding = trace.embedding.to(device=parameter.device, dtype=parameter.dtype)
            holdout_examples.append(CorticalTransferExample.from_hippocampus(
                hippocampus, memory_state, embedding,
                provenance=trace.provenance,
            ))
        if holdout_examples:
            self._pending_cortical_promotion = (
                tuple(holdout_examples),
                operation_provenance + ":autonomous-promotion",
                tuple(sorted(training_provenance)),
            )
        return transfer_report

    def _promote_cortical_candidate_after_sleep(self) -> Optional[CorticalPromotionReport]:
        """Promote after structural evolution so recovery matches the final topology."""
        pending = self._pending_cortical_promotion
        self._pending_cortical_promotion = None
        if pending is None or self.cortical_transfer_candidate is None:
            return None
        holdout_examples, provenance, training_provenance = pending
        live_state = self.agent.cortex.state_dict()
        candidate_state = self.cortical_transfer_candidate.state_dict()
        compatible = set(live_state) == set(candidate_state) and all(
            live_state[key].shape == candidate_state[key].shape
            and live_state[key].dtype == candidate_state[key].dtype
            for key in live_state
        )
        if not compatible:
            # Structural evolution changed topology. Discard the stale candidate
            # and begin a fresh isolated lineage from the new live architecture.
            self.cortical_transfer_candidate = copy.deepcopy(self.agent.cortex)
            self.cortical_candidate_training_provenance.clear()
            self.cortical_live_recovery_state = None
            self.cortical_live_recovery_digest = None
            return None
        promotion = self.cortical_candidate_promoter.evaluate_and_promote(
            self.agent.cortex,
            self.cortical_transfer_candidate,
            holdout_examples,
            provenance=provenance,
            training_provenance=training_provenance,
        )
        self.last_cortical_promotion_report = promotion
        if promotion.promoted:
            self.cortical_live_recovery_state = {
                key: value.detach().cpu().clone()
                for key, value in promotion.recovery_state.items()
            }
            self.cortical_live_recovery_digest = promotion.recovery_digest
        return promotion

    def _consolidate_associative_memory_after_sleep(self, replay_reports):
        replayed_ids = tuple(dict.fromkeys(
            trace_id
            for report in replay_reports
            for trace_id in report.replayed_trace_ids
        ))
        if not replayed_ids:
            return None
        if self.session.cortex_state is None:
            raise RuntimeError("cortex state must exist before associative consolidation")

        traces_by_id = {trace.trace_id: trace for trace in self.replay_buffer.traces()}
        traces = tuple(traces_by_id[item] for item in replayed_ids if item in traces_by_id)
        if not traces:
            return None
        hippocampal_state = self.session.cortex_state.hippocampus
        if self.cortical_associative_memory_state is None:
            self.cortical_associative_memory_state = (
                self.cortical_associative_consolidator.initial_state(
                    hippocampal_state.fast_weights.shape[0],
                    hippocampal_state.fast_weights.shape[-1],
                    device=hippocampal_state.fast_weights.device,
                    dtype=hippocampal_state.fast_weights.dtype,
                )
            )
        report = self.cortical_associative_consolidator.consolidate(
            self.agent.cortex.hippocampus, hippocampal_state,
            self.cortical_associative_memory_state, traces,
        )
        self.cortical_associative_memory_state = report.candidate_state
        return report

    def recall_cortical_associations(
        self, query: torch.Tensor, *, top_k: Optional[int] = None, temperature: float = 1.0
    ) -> torch.Tensor:
        """Retrieve a similarity-weighted association from persistent cortical memory."""
        if self.cortical_associative_memory_state is None:
            return torch.zeros_like(query)
        return self.cortical_associative_consolidator.recall(
            query, self.cortical_associative_memory_state,
            top_k=top_k, temperature=temperature,
        )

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
            step_signature = inspect.signature(self.agent.step)
            self._agent_step_parameters = frozenset(step_signature.parameters)
            self._agent_step_accepts_kwargs = any(
                parameter.kind is inspect.Parameter.VAR_KEYWORD
                for parameter in step_signature.parameters.values()
            )
            if self.sensory_agent_coordinator is not None:
                bind_agent = getattr(self.sensory_agent_coordinator, "bind_agent", None)
                if not callable(bind_agent):
                    raise TypeError(
                        "sensory coordinator must support rebinding after parameter evolution"
                    )
                bind_agent(self.agent)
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
        lifecycle_managed = {
            "cortex_state", "return_cortex_state", "prev_s", "prev_p", "ssm_s",
        }
        supplied_managed = lifecycle_managed.intersection(agent_kwargs)
        if supplied_managed:
            raise ValueError(
                f"lifecycle-managed agent arguments cannot be overridden: {sorted(supplied_managed)}"
            )
        temporal_inputs = {
            "prev_s": self.session.previous_sensory_state,
            "prev_p": self.session.previous_prediction,
            "ssm_s": self.session.ssm_state,
        }
        for name, value in temporal_inputs.items():
            if name in self._agent_step_parameters or self._agent_step_accepts_kwargs:
                agent_kwargs[name] = value
        supplied_learning_runtime = agent_kwargs.get("top_down_learning_runtime")
        if supplied_learning_runtime is not None:
            if (
                self.top_down_learning_runtime is not None
                and supplied_learning_runtime is not self.top_down_learning_runtime
            ):
                raise ValueError(
                    "agent step top-down runtime must match the lifecycle-managed runtime"
                )
            self.top_down_learning_runtime = supplied_learning_runtime
        if self.top_down_learning_runtime is not None:
            agent_kwargs["top_down_learning_runtime"] = self.top_down_learning_runtime

        result = self.agent.step(
            *agent_args,
            cortex_state=self.session.cortex_state,
            return_cortex_state=True,
            cortical_associative_memory_state=self.cortical_associative_memory_state,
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
        self.session.previous_sensory_state = (
            next_state.detach() if torch.is_tensor(next_state) else next_state
        )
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
        structural_report = None
        evolution_result = None
        cortical_transfer_report = None
        associative_consolidation_report = None
        self.last_cortical_promotion_report = None
        if decision.should_sleep:
            cycle_started = time.perf_counter()
            limit = self.config.replay_limit if replay_limit is None else replay_limit
            if isinstance(limit, bool) or not isinstance(limit, int) or limit < 0:
                raise ValueError("replay_limit must be a non-negative integer")
            reports = self._run_sleep_cycle(limit)
            cortical_transfer_report = self._consolidate_cortex_after_sleep(reports)
            associative_consolidation_report = self._consolidate_associative_memory_after_sleep(reports)
            structural_report, evolution_result = self._evolve_after_sleep(
                surprise_value, pruning_stream_index
            )
            self._promote_cortical_candidate_after_sleep()
            transfer = cortical_transfer_report
            promotion = self.last_cortical_promotion_report
            prior_sleep_history = self.sleep_cycle_history.history
            next_cycle_index = (
                prior_sleep_history[-1]["cycle_index"] + 1
                if prior_sleep_history else 1
            )
            self.sleep_cycle_history.record(
                cycle_index=next_cycle_index,
                step_index=self.step_index,
                sleep_pressure=decision.smoothed_pressure,
                replayed_traces=sum(len(report.replayed_trace_ids) for report in reports),
                skipped_traces=sum(len(report.skipped_trace_ids) for report in reports),
                transfer_examples=0 if transfer is None else transfer.example_count,
                transfer_optimizer_steps=0 if transfer is None else transfer.optimizer_steps,
                transfer_initial_loss=None if transfer is None else transfer.initial_loss,
                transfer_final_loss=None if transfer is None else transfer.final_loss,
                promotion_evaluated=promotion is not None,
                promoted=False if promotion is None else promotion.promoted,
                relative_improvement=None if promotion is None else promotion.relative_improvement,
                required_improvement=None if promotion is None else promotion.required_improvement,
                promotion_evaluation_seconds=0.0 if promotion is None else promotion.evaluation_seconds,
                cycle_wall_seconds=time.perf_counter() - cycle_started,
            )
        return BrainLifecycleStep(
            agent_result=(action, next_state, prediction, ssm_state, score, mode, cortex_state),
            sleep_decision=decision,
            replay_reports=reports,
            structural_report=structural_report,
            evolution_result=evolution_result,
            cortical_transfer_report=cortical_transfer_report,
            cortical_promotion_report=self.last_cortical_promotion_report,
            associative_consolidation_report=associative_consolidation_report,
        )

    def step_multimodal(
        self,
        *,
        signals: Sequence[EncodedSensorySignal] = (),
        text: Optional[str] = None,
        surprise: float,
        importance: float = 0.5,
        conflict: float = 0.0,
        urgency: float = 0.0,
        provenance: str = "multimodal.experience",
        replay_limit: Optional[int] = None,
        pruning_stream_index: Optional[int] = None,
        plasticity_dt_ms: float | None = None,
        plasticity_modulator: float | torch.Tensor | None = None,
        **agent_kwargs,
    ) -> BrainLifecycleStep:
        """Run one lifecycle step from supplied encoded senses and/or text.

        Supplied sensory signals are projected through the lifecycle's
        SensoryAgentCoordinator without invoking live capture. Text is
        tokenized by the agent's existing tokenizer and processed by its
        language embedding/SSM path. Missing sensor channels remain masked.
        """
        if text is not None and not isinstance(text, str):
            raise TypeError("text must be a string or None")
        try:
            supplied_signals = tuple(signals)
        except TypeError as exc:
            raise TypeError("signals must be an iterable of EncodedSensorySignal values") from exc
        if not supplied_signals and text is None:
            raise ValueError("at least one encoded sensory signal or text input is required")
        if any(not isinstance(item, EncodedSensorySignal) for item in supplied_signals):
            raise TypeError("signals must contain only EncodedSensorySignal values")
        supported_modalities = {
            SensorModality.SCREEN,
            SensorModality.CAMERA,
            SensorModality.MICROPHONE,
            SensorModality.SYSTEM_AUDIO,
        }
        if any(item.modality not in supported_modalities for item in supplied_signals):
            raise ValueError(
                "multimodal lifecycle input supports screen, camera, microphone, and system audio signals"
            )
        identities = [
            (item.modality, item.source, item.sequence) for item in supplied_signals
        ]
        if len(set(identities)) != len(identities):
            raise ValueError("duplicate modality/source/sequence in multimodal input")
        reserved = {"modality_mask", "text_token_ids", "text_ctx"}
        overlap = reserved.intersection(agent_kwargs)
        if overlap:
            raise ValueError(
                f"multimodal input arguments are lifecycle-managed: {sorted(overlap)}"
            )

        parameter = next(self.agent.parameters(), None)
        device = parameter.device if parameter is not None else torch.device("cpu")
        dtype = (
            parameter.dtype
            if parameter is not None and parameter.is_floating_point()
            else torch.float32
        )
        hidden_dim = getattr(getattr(self.agent, "cortex", None), "hidden_dim", None)
        if isinstance(hidden_dim, bool) or not isinstance(hidden_dim, int) or hidden_dim < 1:
            raise TypeError("agent cortex must expose a positive hidden_dim")

        plasticity_reports = ()
        if self.sensory_agent_coordinator is not None:
            project = getattr(self.sensory_agent_coordinator, "project_signals", None)
            if not callable(project):
                raise TypeError("sensory coordinator must expose project_signals()")
            channels, modality_mask, plasticity_reports = project(
                supplied_signals,
                plasticity_dt_ms=plasticity_dt_ms,
                plasticity_modulator=plasticity_modulator,
            )
        else:
            if supplied_signals:
                raise ValueError(
                    "encoded sensory signals require a SensoryAgentCoordinator"
                )
            if plasticity_dt_ms is not None or plasticity_modulator is not None:
                raise ValueError(
                    "sensory plasticity inputs require a SensoryAgentCoordinator"
                )
            channels = torch.zeros(
                (1, 3, hidden_dim), device=device, dtype=dtype
            )
            modality_mask = torch.zeros((1, 3), device=device, dtype=torch.bool)

        if channels.shape != (1, 3, hidden_dim):
            raise ValueError("multimodal coordinator must return [1, 3, hidden_dim] channels")
        if modality_mask.shape != (1, 3):
            raise ValueError("multimodal coordinator must return a [1, 3] modality mask")

        if text is not None:
            tokenizer = getattr(self.agent, "tokenizer", None)
            if tokenizer is None or not callable(getattr(tokenizer, "encode", None)):
                raise TypeError("agent must expose tokenizer.encode() for text input")
            token_ids = tokenizer.encode(text, add_special_tokens=False)
            if not token_ids:
                bos_id = getattr(tokenizer, "BOS_ID", None)
                if bos_id is None:
                    raise ValueError("agent tokenizer cannot encode empty text")
                token_ids = [bos_id]
            text_token_ids = torch.tensor(
                [token_ids], device=device, dtype=torch.long
            )
            if (
                "text_token_ids" not in self._agent_step_parameters
                and not self._agent_step_accepts_kwargs
            ):
                raise TypeError("agent.step() does not support text_token_ids")
            agent_kwargs["text_token_ids"] = text_token_ids

        learning_runtime = self.top_down_learning_runtime
        coordinator_learning = (
            getattr(self.sensory_agent_coordinator, "top_down_learning_runtime", None)
            if self.sensory_agent_coordinator is not None else None
        )
        if (
            learning_runtime is not None
            and coordinator_learning is not None
            and learning_runtime is not coordinator_learning
        ):
            raise ValueError(
                "sensory coordinator and lifecycle must share the same top-down learning runtime"
            )
        learning_runtime = learning_runtime or coordinator_learning
        if learning_runtime is not None:
            self.top_down_learning_runtime = learning_runtime
            if supplied_signals and self.sensory_agent_coordinator is not None:
                requests = self.sensory_agent_coordinator.build_prediction_requests(
                    supplied_signals
                )
                if requests:
                    agent_kwargs["top_down_prediction_requests"] = requests
                    agent_kwargs["top_down_learning_runtime"] = learning_runtime

        agent_kwargs["modality_mask"] = modality_mask
        result = self.step(
            channels[:, 0, :],
            channels[:, 1, :],
            channels[:, 2, :],
            surprise=surprise,
            importance=importance,
            conflict=conflict,
            urgency=urgency,
            provenance=provenance,
            replay_limit=replay_limit,
            pruning_stream_index=pruning_stream_index,
            **agent_kwargs,
        )
        return replace(
            result,
            sensory_plasticity_reports=tuple(plasticity_reports),
        )

    def step_text(self, text: str, **kwargs) -> BrainLifecycleStep:
        """Convenience entry point for a text-only lifecycle experience."""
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
                "metadata": trace.metadata,
            })
        return {
            "schema_version": 1,
            "step_index": self.step_index,
            "awake_steps": self.awake_steps,
            "last_surprise": self.last_surprise,
            "sleep_pressure_state": asdict(self.sleep_pressure_state),
            "replay_capacity": self.replay_buffer.capacity,
            "traces": traces,
            "cortical_associative_memory": (
                None if self.cortical_associative_memory_state is None
                else self.cortical_associative_memory_state.to_dict()
            ),
            "cortical_transfer_candidate": (
                None if self.cortical_transfer_candidate is None
                else {
                    key: value.detach().cpu().tolist()
                    for key, value in self.cortical_transfer_candidate.state_dict().items()
                }
            ),
            "cortical_candidate_training_provenance": sorted(
                self.cortical_candidate_training_provenance
            ),
            "cortical_promotion_history": self.cortical_candidate_promoter.state_dict(),
            "sleep_cycle_metrics": self.sleep_cycle_history.state_dict(),
            "cortical_live_recovery": (
                None if self.cortical_live_recovery_state is None
                else {
                    "state": {
                        key: value.detach().cpu().clone()
                        for key, value in self.cortical_live_recovery_state.items()
                    },
                    "digest": self.cortical_live_recovery_digest,
                }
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
                metadata=item.get("metadata", {}),
            ))
        if len(restored_traces) > self.replay_buffer.capacity:
            raise ValueError("checkpoint contains too many replay traces")
        restored_buffer = HippocampalEpisodicReplayBuffer(self.replay_buffer.capacity)
        for trace in restored_traces:
            restored_buffer.add(trace)
        self.replay_buffer = restored_buffer
        associative_payload = payload.get("cortical_associative_memory")
        self.cortical_associative_memory_state = (
            None if associative_payload is None
            else CorticalAssociativeMemoryState.from_dict(
                associative_payload, device=target_device
            )
        )
        if self.cortical_associative_memory_state is not None:
            expected_hidden = self.agent.cortex.hippocampus.hidden_dim
            if self.cortical_associative_memory_state.hidden_dim != expected_hidden:
                raise ValueError("checkpoint cortical associative memory dimension mismatch")
        candidate_payload = payload.get("cortical_transfer_candidate")
        self.cortical_transfer_candidate = None
        provenance_payload = payload.get("cortical_candidate_training_provenance", [])
        if not isinstance(provenance_payload, list) or any(
            not isinstance(item, str) or not item.strip() for item in provenance_payload
        ):
            raise ValueError("invalid cortical candidate training provenance checkpoint")
        self.cortical_candidate_training_provenance = set(provenance_payload)
        self.last_cortical_promotion_report = None
        history_payload = payload.get("cortical_promotion_history")
        if history_payload is None:
            self.cortical_candidate_promoter.load_state_dict({
                "schema_version": 1,
                "history_limit": self.cortical_candidate_promoter.history_limit,
                "history": [],
            })
        else:
            self.cortical_candidate_promoter.load_state_dict(history_payload)
        sleep_metrics_payload = payload.get("sleep_cycle_metrics")
        if sleep_metrics_payload is None:
            self.sleep_cycle_history = SleepCycleMetrics(history_limit=128)
        else:
            self.sleep_cycle_history.load_state_dict(sleep_metrics_payload)
        if candidate_payload is not None:
            if not isinstance(candidate_payload, dict):
                raise ValueError("invalid cortical transfer candidate checkpoint")
            candidate = copy.deepcopy(self.agent.cortex).to(target_device)
            template = candidate.state_dict()
            if set(candidate_payload) != set(template):
                raise ValueError("cortical transfer candidate architecture mismatch")
            restored_candidate_state = {}
            for key, reference in template.items():
                tensor = torch.as_tensor(
                    candidate_payload[key], dtype=reference.dtype, device=target_device
                )
                if tensor.shape != reference.shape:
                    raise ValueError("cortical transfer candidate tensor shape mismatch")
                if tensor.is_floating_point() and not torch.isfinite(tensor).all().item():
                    raise ValueError("cortical transfer candidate contains non-finite state")
                restored_candidate_state[key] = tensor
            candidate.load_state_dict(restored_candidate_state, strict=True)
            self.cortical_transfer_candidate = candidate
        recovery_payload = payload.get("cortical_live_recovery")
        self.cortical_live_recovery_state = None
        self.cortical_live_recovery_digest = None
        if recovery_payload is not None:
            if not isinstance(recovery_payload, dict) or not isinstance(recovery_payload.get("state"), dict):
                raise ValueError("invalid cortical live recovery checkpoint")
            recovery_template = self.agent.cortex.state_dict()
            recovery_values = {}
            if set(recovery_payload["state"]) != set(recovery_template):
                raise ValueError("cortical live recovery architecture mismatch")
            for key, reference in recovery_template.items():
                tensor = torch.as_tensor(
                    recovery_payload["state"][key],
                    dtype=reference.dtype, device="cpu",
                )
                if tensor.shape != reference.shape:
                    raise ValueError("cortical live recovery tensor shape mismatch")
                if (tensor.is_floating_point() or tensor.is_complex()) and not torch.isfinite(tensor).all().item():
                    raise ValueError("cortical live recovery contains non-finite state")
                recovery_values[key] = tensor.clone()
            digest = self.cortical_candidate_promoter.state_digest(recovery_values)
            if digest != recovery_payload.get("digest"):
                raise ValueError("cortical live recovery digest mismatch")
            self.cortical_live_recovery_state = recovery_values
            self.cortical_live_recovery_digest = digest
        self.step_index = step_index
        self.awake_steps = awake_steps
        self.last_surprise = _unit_interval("last_surprise", payload["last_surprise"])
        self.sleep_pressure_state = restored_pressure

    def restore_cortical_live_recovery(self) -> None:
        """Restore the last pre-promotion live cortex from its verified checkpoint."""
        if self.cortical_live_recovery_state is None or not self.cortical_live_recovery_digest:
            raise ValueError("no verified cortical live recovery point is available")
        if self.cortical_candidate_promoter.state_digest(self.cortical_live_recovery_state) != self.cortical_live_recovery_digest:
            raise ValueError("cortical live recovery digest mismatch")
        current = self.agent.cortex.state_dict()
        if set(current) != set(self.cortical_live_recovery_state):
            raise ValueError("cortical live recovery architecture mismatch")
        self.agent.cortex.load_state_dict(self.cortical_live_recovery_state, strict=True)
        if self.cortical_candidate_promoter.state_digest(self.agent.cortex.state_dict()) != self.cortical_live_recovery_digest:
            raise RuntimeError("cortical live recovery failed post-restore integrity verification")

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
        runtime_state = {}
        if self.top_down_learning_runtime is not None:
            runtime_state["top_down_learning"] = self.top_down_learning_runtime.state_dict()
        if self.sensory_agent_coordinator is not None:
            plasticity_runtime = self.sensory_agent_coordinator.plasticity_runtime
            runtime_state["sensory_agent_coordinator"] = {
                "projection_state": self.sensory_agent_coordinator.state_dict(),
                "plasticity_state": (
                    None if plasticity_runtime is None else plasticity_runtime.to_sections()
                ),
            }
        if not runtime_state:
            runtime_state = None
        path = self.checkpoint_store.save(
            self.agent, session=checkpoint_session, optimizer=optimizer,
            metadata={"brain_lifecycle": self.state_dict()},
            runtime_state=runtime_state,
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
        runtime_state = restored.get("runtime_state") or {}
        saved_top_down = runtime_state.get("top_down_learning")
        if self.top_down_learning_runtime is None and saved_top_down is not None:
            raise ValueError(
                "checkpoint contains top-down learning state but no runtime was configured"
            )
        if self.top_down_learning_runtime is not None:
            if saved_top_down is None:
                raise ValueError("checkpoint is missing configured top-down learning state")
            self.top_down_learning_runtime.load_state_dict(saved_top_down)

        saved_sensory = runtime_state.get("sensory_agent_coordinator")
        if self.sensory_agent_coordinator is None and saved_sensory is not None:
            raise ValueError(
                "checkpoint contains sensory coordinator state but no coordinator was configured"
            )
        if self.sensory_agent_coordinator is not None:
            if not isinstance(saved_sensory, dict):
                raise ValueError("checkpoint is missing configured sensory coordinator state")
            projection_state = saved_sensory.get("projection_state")
            if not isinstance(projection_state, dict):
                raise ValueError("checkpoint sensory projection state is malformed")
            self.sensory_agent_coordinator.load_state_dict(projection_state, strict=True)
            plasticity_state = saved_sensory.get("plasticity_state")
            plasticity_runtime = self.sensory_agent_coordinator.plasticity_runtime
            if plasticity_runtime is None and plasticity_state is not None:
                raise ValueError(
                    "checkpoint contains sensory plasticity state but no runtime was configured"
                )
            if plasticity_runtime is not None:
                if plasticity_state is None:
                    raise ValueError("checkpoint is missing configured sensory plasticity state")
                plasticity_runtime.load_sections(plasticity_state)
        return restored


__all__ = [
    "BrainLifecycleConfig", "BrainLifecycleStep", "ContinuousBrainLifecycleRuntime",
]
