"""Sleep-inspired control primitives and an adapter for the legacy consolidator.

The stage scheduler is an engineering schedule, not a physiological sleep model.
The adapter delegates actual parameter updates to evolution.sleep_consolidator.
Callers must supply a separately snapshotted candidate model/workspace; this
module cannot prove that the consolidator is isolated from the live model.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
from enum import Enum
import math
from typing import Optional, Protocol, Sequence, Tuple


def _unit(name: str, value: float) -> None:
    if not math.isfinite(value) or not 0.0 <= value <= 1.0:
        raise ValueError(f"{name} must be finite and within [0, 1]")


@dataclass(frozen=True)
class SleepSignals:
    experience_load: float
    unconsolidated_memory_load: float
    prediction_error_load: float
    memory_conflict_load: float
    elapsed_awake_fraction: float
    urgency: float = 0.0

    def __post_init__(self):
        for name in ("experience_load", "unconsolidated_memory_load",
                     "prediction_error_load", "memory_conflict_load",
                     "elapsed_awake_fraction", "urgency"):
            _unit(name, getattr(self, name))


@dataclass(frozen=True)
class SleepPressureConfig:
    experience_weight: float = 0.15
    memory_weight: float = 0.30
    prediction_error_weight: float = 0.20
    conflict_weight: float = 0.15
    elapsed_time_weight: float = 0.20
    ema_alpha: float = 0.25
    trigger_threshold: float = 0.65
    urgency_defer_threshold: float = 0.80
    consecutive_steps: int = 3
    cooldown_steps: int = 100

    def __post_init__(self):
        weights = (self.experience_weight, self.memory_weight,
                   self.prediction_error_weight, self.conflict_weight,
                   self.elapsed_time_weight)
        if any(not math.isfinite(v) or v < 0 for v in weights):
            raise ValueError("weights must be finite and non-negative")
        if not math.isclose(sum(weights), 1.0, rel_tol=1e-6, abs_tol=1e-6):
            raise ValueError("sleep pressure weights must sum to 1")
        for name in ("ema_alpha", "trigger_threshold", "urgency_defer_threshold"):
            _unit(name, getattr(self, name))
        if self.consecutive_steps < 1 or self.cooldown_steps < 0:
            raise ValueError("invalid debounce or cooldown configuration")


@dataclass(frozen=True)
class SleepPressureState:
    ema_pressure: Optional[float] = None
    consecutive_high_steps: int = 0
    last_step: int = -1
    last_trigger_step: Optional[int] = None


@dataclass(frozen=True)
class SleepTriggerDecision:
    pressure: float
    smoothed_pressure: float
    should_sleep: bool
    deferred_for_urgency: bool
    reason: str


class SleepPressureController:
    def __init__(self, config: SleepPressureConfig = SleepPressureConfig()):
        self.config = config

    def step(self, signals: SleepSignals, state: SleepPressureState,
             step_index: int) -> tuple[SleepTriggerDecision, SleepPressureState]:
        if step_index <= state.last_step:
            raise ValueError("step_index must be strictly increasing")
        c = self.config
        pressure = (
            c.experience_weight * signals.experience_load
            + c.memory_weight * signals.unconsolidated_memory_load
            + c.prediction_error_weight * signals.prediction_error_load
            + c.conflict_weight * signals.memory_conflict_load
            + c.elapsed_time_weight * signals.elapsed_awake_fraction
        )
        smoothed = pressure if state.ema_pressure is None else (
            c.ema_alpha * pressure + (1.0 - c.ema_alpha) * state.ema_pressure
        )
        high_steps = state.consecutive_high_steps + 1 if smoothed >= c.trigger_threshold else 0
        deferred = signals.urgency >= c.urgency_defer_threshold
        cooling = (state.last_trigger_step is not None
                   and step_index - state.last_trigger_step < c.cooldown_steps)
        triggered = high_steps >= c.consecutive_steps and not deferred and not cooling
        reason = ("urgent_work_deferred" if deferred else "cooldown" if cooling
                  else "pressure_threshold_reached" if triggered
                  else "debouncing" if high_steps else "below_threshold")
        next_state = SleepPressureState(
            ema_pressure=smoothed, consecutive_high_steps=high_steps,
            last_step=step_index,
            last_trigger_step=step_index if triggered else state.last_trigger_step,
        )
        return SleepTriggerDecision(pressure, smoothed, triggered, deferred, reason), next_state


class SleepStage(str, Enum):
    AWAKE = "awake"
    NREM_SLOW_WAVE = "nrem_slow_wave_like"
    NREM_SPINDLE = "nrem_spindle_like"
    REM = "rem_like"


@dataclass(frozen=True)
class SleepStageSegment:
    stage: SleepStage
    duration_steps: int

    def __post_init__(self):
        if self.stage is SleepStage.AWAKE or self.duration_steps < 1:
            raise ValueError("sleep segment requires a sleep stage and positive duration")


@dataclass(frozen=True)
class SleepStageState:
    active: bool = False
    segment_index: int = 0
    steps_in_segment: int = 0
    cycle_step: int = 0
    completed_cycles: int = 0


@dataclass(frozen=True)
class SleepStageSnapshot:
    stage: SleepStage
    state: SleepStageState


class SleepStageManager:
    """Deterministic configured schedule; it does not infer physiological stages."""
    def __init__(self, segments: Sequence[SleepStageSegment]):
        if not segments:
            raise ValueError("at least one sleep segment is required")
        self.segments = tuple(segments)

    def start(self, state: SleepStageState) -> SleepStageSnapshot:
        if state.active:
            raise ValueError("sleep cycle is already active")
        return SleepStageSnapshot(self.segments[0].stage, SleepStageState(active=True))

    def advance(self, state: SleepStageState) -> SleepStageSnapshot:
        if not state.active:
            raise ValueError("cannot advance an inactive sleep cycle")
        steps = state.steps_in_segment + 1
        index, completed = state.segment_index, state.completed_cycles
        if steps >= self.segments[index].duration_steps:
            steps = 0
            index += 1
            if index == len(self.segments):
                index, completed = 0, completed + 1
        next_state = SleepStageState(True, index, steps, state.cycle_step + 1, completed)
        return SleepStageSnapshot(self.segments[index].stage, next_state)

    @staticmethod
    def finish(state: SleepStageState) -> SleepStageState:
        if not state.active:
            raise ValueError("sleep cycle is not active")
        return SleepStageState(completed_cycles=state.completed_cycles)


@dataclass(frozen=True)
class ReplayMemory:
    memory_id: str
    importance: float
    recency: float
    uncertainty: float
    conflict: float = 0.0
    replay_count: int = 0
    provenance: str = ""

    def __post_init__(self):
        if not self.memory_id.strip() or self.replay_count < 0:
            raise ValueError("invalid memory identity or replay_count")
        for name in ("importance", "recency", "uncertainty", "conflict"):
            _unit(name, getattr(self, name))


@dataclass(frozen=True)
class ReplaySelection:
    memory_id: str
    priority: float
    provenance: str


class MemoryReplaySelector:
    """Ranks metadata only; payload retrieval remains the memory adapter's job."""
    def __init__(self, importance_weight=0.40, recency_weight=0.20,
                 uncertainty_weight=0.20, conflict_weight=0.20,
                 replay_penalty=0.05):
        weights = (importance_weight, recency_weight, uncertainty_weight, conflict_weight)
        if any(not math.isfinite(v) or v < 0 for v in weights):
            raise ValueError("replay weights must be finite and non-negative")
        if not math.isclose(sum(weights), 1.0, rel_tol=1e-6, abs_tol=1e-6):
            raise ValueError("replay weights must sum to 1")
        if not math.isfinite(replay_penalty) or replay_penalty < 0:
            raise ValueError("replay_penalty must be finite and non-negative")
        self.weights, self.replay_penalty = weights, replay_penalty

    def select(self, memories: Sequence[ReplayMemory], limit: int) -> Tuple[ReplaySelection, ...]:
        if limit < 0:
            raise ValueError("limit must be non-negative")
        if len({m.memory_id for m in memories}) != len(memories):
            raise ValueError("memory_id values must be unique")
        iw, rw, uw, cw = self.weights
        ranked = []
        for m in memories:
            score = (iw*m.importance + rw*m.recency + uw*m.uncertainty
                     + cw*m.conflict - self.replay_penalty*m.replay_count)
            ranked.append(ReplaySelection(m.memory_id, score, m.provenance))
        ranked.sort(key=lambda item: (-item.priority, item.memory_id))
        return tuple(ranked[:limit])


class ConsolidatorProtocol(Protocol):
    def consolidate(self, episodic_buffer: list, optimizer: object) -> int: ...


@dataclass(frozen=True)
class SleepConsolidationResult:
    stage: SleepStage
    updates: int
    baseline_snapshot_id: str
    candidate_snapshot_id: str


class SleepConsolidationRunner:
    """Delegates NREM replay updates to the repository's existing consolidator.

    The supplied consolidator MUST reference a model restored into an isolated
    candidate workspace. Snapshot IDs are audit metadata, not proof of isolation.
    """
    _ALLOWED_STAGES = frozenset({SleepStage.NREM_SLOW_WAVE, SleepStage.NREM_SPINDLE})

    def run(self, consolidator: ConsolidatorProtocol, episodic_buffer: list,
            optimizer: object, stage: SleepStage, *,
            baseline_snapshot_id: str, candidate_snapshot_id: str) -> SleepConsolidationResult:
        if stage not in self._ALLOWED_STAGES:
            raise ValueError("existing SleepConsolidator replay is only scheduled in NREM-like stages")
        if not baseline_snapshot_id.strip() or not candidate_snapshot_id.strip():
            raise ValueError("baseline and candidate snapshot IDs are required")
        if baseline_snapshot_id == candidate_snapshot_id:
            raise ValueError("candidate snapshot must be distinct from baseline snapshot")
        if not isinstance(episodic_buffer, list):
            raise TypeError("episodic_buffer must be a list")
        updates = consolidator.consolidate(episodic_buffer, optimizer)
        if not isinstance(updates, int) or updates < 0:
            raise ValueError("consolidator must return a non-negative update count")
        return SleepConsolidationResult(stage, updates, baseline_snapshot_id, candidate_snapshot_id)


@dataclass(frozen=True)
class SleepQualityMetrics:
    retention: float
    generalization: float
    interference: float
    predictive_calibration: float

    def __post_init__(self):
        for name in ("retention", "generalization", "interference", "predictive_calibration"):
            _unit(name, getattr(self, name))


@dataclass(frozen=True)
class SleepEvaluation:
    accepted: bool
    baseline: SleepQualityMetrics
    candidate: SleepQualityMetrics
    regressions: Tuple[str, ...]
    artifact_id: Optional[str] = None


@dataclass(frozen=True)
class SleepEvaluationPolicy:
    retention_tolerance: float = 0.01
    generalization_tolerance: float = 0.01
    interference_tolerance: float = 0.01
    calibration_tolerance: float = 0.01

    def __post_init__(self):
        for name in ("retention_tolerance", "generalization_tolerance",
                     "interference_tolerance", "calibration_tolerance"):
            value = getattr(self, name)
            if not math.isfinite(value) or value < 0:
                raise ValueError(f"{name} must be finite and non-negative")

    def evaluate(self, baseline: SleepQualityMetrics, candidate: SleepQualityMetrics,
                 artifact_id: Optional[str] = None) -> SleepEvaluation:
        regressions = []
        checks = (
            ("retention", baseline.retention, candidate.retention, self.retention_tolerance, True),
            ("generalization", baseline.generalization, candidate.generalization, self.generalization_tolerance, True),
            ("interference", baseline.interference, candidate.interference, self.interference_tolerance, False),
            ("predictive_calibration", baseline.predictive_calibration,
             candidate.predictive_calibration, self.calibration_tolerance, True),
        )
        for name, before, after, tolerance, higher_is_better in checks:
            degradation = before - after if higher_is_better else after - before
            # Avoid treating floating-point representation noise at the exact
            # tolerance boundary as a real regression.
            exceeds_tolerance = degradation > tolerance and not math.isclose(
                degradation, tolerance, rel_tol=1e-9, abs_tol=1e-12
            )
            if exceeds_tolerance:
                regressions.append(name)
        return SleepEvaluation(not regressions, baseline, candidate,
                               tuple(regressions), artifact_id)


__all__ = [
    "SleepSignals", "SleepPressureConfig", "SleepPressureState",
    "SleepTriggerDecision", "SleepPressureController", "SleepStage",
    "SleepStageSegment", "SleepStageState", "SleepStageSnapshot",
    "SleepStageManager", "ReplayMemory", "ReplaySelection",
    "MemoryReplaySelector", "ConsolidatorProtocol", "SleepConsolidationResult",
    "SleepConsolidationRunner", "SleepQualityMetrics", "SleepEvaluation",
    "SleepEvaluationPolicy",
]


@dataclass(frozen=True)
class EpisodicTensorTrace:
    """One detached hippocampal input pattern plus replay metadata.

    Embeddings are stored as CPU tensors so the buffer is portable across
    runtime devices. A trace is an input pattern, not a semantic memory record.
    """
    trace_id: str
    embedding: "torch.Tensor"
    importance: float
    recency: float
    uncertainty: float
    conflict: float = 0.0
    created_step: int = 0
    provenance: str = ""
    replay_count: int = 0

    def __post_init__(self):
        import torch
        if not isinstance(self.trace_id, str) or not self.trace_id.strip():
            raise ValueError("trace_id must be a non-empty string")
        if not torch.is_tensor(self.embedding) or self.embedding.ndim != 2:
            raise ValueError("embedding must be a [batch, hidden] tensor")
        if self.embedding.shape[0] < 1 or self.embedding.shape[1] < 1:
            raise ValueError("embedding dimensions must be positive")
        if not torch.is_floating_point(self.embedding) or not torch.isfinite(self.embedding).all():
            raise ValueError("embedding must be a finite floating-point tensor")
        if self.created_step < 0 or self.replay_count < 0:
            raise ValueError("created_step and replay_count must be non-negative")
        for name in ("importance", "recency", "uncertainty", "conflict"):
            _unit(name, getattr(self, name))
        object.__setattr__(
            self, "embedding",
            self.embedding.detach().to(device="cpu").contiguous().clone(),
        )


@dataclass(frozen=True)
class HippocampalReplayReport:
    replayed_trace_ids: Tuple[str, ...]
    skipped_trace_ids: Tuple[str, ...]
    candidate_state: "object"
    baseline_state_unchanged: bool
    module_parameters_unchanged: bool
    provenance: Tuple[str, ...]


class HippocampalEpisodicReplayBuffer:
    """Bounded replay buffer for detached hippocampal fast-weight input traces.

    Replay updates only a cloned HippocampalMemoryState. It does not update
    cortical model parameters or claim hippocampal-to-cortical transfer.
    """
    def __init__(self, capacity: int, selector: Optional[MemoryReplaySelector] = None):
        if capacity < 1:
            raise ValueError("capacity must be positive")
        self.capacity = int(capacity)
        self.selector = selector or MemoryReplaySelector()
        self._traces = {}

    def __len__(self) -> int:
        return len(self._traces)

    def add(self, trace: EpisodicTensorTrace) -> Optional[str]:
        if not isinstance(trace, EpisodicTensorTrace):
            raise TypeError("trace must be an EpisodicTensorTrace")
        if trace.trace_id in self._traces:
            raise ValueError(f"duplicate trace_id: {trace.trace_id}")
        if self._traces:
            exemplar = next(iter(self._traces.values())).embedding
            if (trace.embedding.shape != exemplar.shape
                    or trace.embedding.dtype != exemplar.dtype):
                raise ValueError("all traces must share embedding shape and dtype")
        evicted = None
        if len(self._traces) >= self.capacity:
            oldest = min(
                self._traces.values(),
                key=lambda item: (item.created_step, item.trace_id),
            )
            evicted = oldest.trace_id
            del self._traces[evicted]
        self._traces[trace.trace_id] = trace
        return evicted

    def traces(self) -> Tuple[EpisodicTensorTrace, ...]:
        return tuple(sorted(
            self._traces.values(), key=lambda item: (item.created_step, item.trace_id)
        ))

    def replay(
        self, hippocampus, baseline_state, *, limit: int,
    ) -> HippocampalReplayReport:
        import torch
        from core.dynamic_circuits import HippocampalFastMemory
        from core.neural_state import HippocampalMemoryState

        if not isinstance(hippocampus, HippocampalFastMemory):
            raise TypeError("hippocampus must be a HippocampalFastMemory")
        if not isinstance(baseline_state, HippocampalMemoryState):
            raise TypeError("baseline_state must be a HippocampalMemoryState")
        if limit < 0:
            raise ValueError("limit must be non-negative")
        if baseline_state.fast_weights.ndim != 3:
            raise ValueError("baseline fast_weights must have [batch, hidden, hidden] shape")
        if tuple(baseline_state.fast_weights.shape[1:]) != (
            hippocampus.hidden_dim, hippocampus.hidden_dim
        ):
            raise ValueError("baseline state dimensions do not match hippocampus")
        if baseline_state.fast_weights.device != hippocampus.key_proj.weight.device:
            raise ValueError("baseline state and hippocampus must be on the same device")
        if baseline_state.fast_weights.dtype != hippocampus.key_proj.weight.dtype:
            raise ValueError("baseline state and hippocampus must use the same dtype")

        baseline_copy = baseline_state.fast_weights.detach().clone()
        parameter_copies = [
            parameter.detach().clone() for parameter in hippocampus.parameters()
        ]
        ranked = self.selector.select(
            tuple(ReplayMemory(
                memory_id=item.trace_id,
                importance=item.importance,
                recency=item.recency,
                uncertainty=item.uncertainty,
                conflict=item.conflict,
                replay_count=item.replay_count,
                provenance=item.provenance,
            ) for item in self._traces.values()),
            limit,
        )
        selected_ids = tuple(item.memory_id for item in ranked)
        selected = [self._traces[trace_id] for trace_id in selected_ids]
        candidate = baseline_state.clone()
        skipped = []
        replayed = []
        with torch.no_grad():
            for trace in selected:
                embedding = trace.embedding.to(
                    device=candidate.fast_weights.device,
                    dtype=candidate.fast_weights.dtype,
                )
                if tuple(embedding.shape) != (
                    candidate.fast_weights.shape[0], hippocampus.hidden_dim
                ):
                    skipped.append(trace.trace_id)
                    continue
                candidate = hippocampus.update(
                    embedding, candidate, surprise_error=trace.uncertainty
                )
                replayed.append(trace.trace_id)

        for trace_id in replayed:
            trace = self._traces[trace_id]
            self._traces[trace_id] = EpisodicTensorTrace(
                trace_id=trace.trace_id,
                embedding=trace.embedding,
                importance=trace.importance,
                recency=trace.recency,
                uncertainty=trace.uncertainty,
                conflict=trace.conflict,
                created_step=trace.created_step,
                provenance=trace.provenance,
                replay_count=trace.replay_count + 1,
            )
        return HippocampalReplayReport(
            replayed_trace_ids=tuple(replayed),
            skipped_trace_ids=tuple(skipped),
            candidate_state=candidate,
            baseline_state_unchanged=torch.equal(
                baseline_copy, baseline_state.fast_weights
            ),
            module_parameters_unchanged=all(
                torch.equal(before, after)
                for before, after in zip(parameter_copies, hippocampus.parameters())
            ),
            provenance=tuple(self._traces[item].provenance for item in replayed),
        )


__all__ += [
    "EpisodicTensorTrace", "HippocampalReplayReport",
    "HippocampalEpisodicReplayBuffer",
]


class HippocampalReplayRunner:
    """Run fast-weight episodic replay only in the configured slow-wave-like stage."""
    def run(self, buffer: HippocampalEpisodicReplayBuffer, hippocampus,
            baseline_state, stage: SleepStage, *, limit: int) -> HippocampalReplayReport:
        if stage is not SleepStage.NREM_SLOW_WAVE:
            raise ValueError("hippocampal episodic replay is only scheduled in NREM_SLOW_WAVE")
        if not isinstance(buffer, HippocampalEpisodicReplayBuffer):
            raise TypeError("buffer must be a HippocampalEpisodicReplayBuffer")
        return buffer.replay(hippocampus, baseline_state, limit=limit)


__all__ += ["HippocampalReplayRunner"]


@dataclass(frozen=True)
class CortexSleepIntegrationReport:
    """Candidate CortexState with hippocampal replay installed, not live-mutated."""

    replay_report: HippocampalReplayReport
    candidate_state: "CortexState"
    baseline_state_unchanged: bool


class CortexSleepIntegrator:
    """Integrate NREM hippocampal replay into a candidate cortical runtime state.

    Router fatigue and astrocyte context are carried forward unchanged. Only
    the hippocampal fast-weight state is replaced by the replay candidate.
    The caller decides when to install/persist the returned CortexState.
    """

    def __init__(self, runner: Optional[HippocampalReplayRunner] = None):
        self.runner = runner or HippocampalReplayRunner()

    def run(
        self,
        buffer: HippocampalEpisodicReplayBuffer,
        cortex,
        baseline_state,
        stage: SleepStage,
        *,
        limit: int,
    ) -> CortexSleepIntegrationReport:
        from core.neural_state import CortexState

        if not isinstance(baseline_state, CortexState):
            raise TypeError("baseline_state must be a CortexState")
        if not hasattr(cortex, "hippocampus"):
            raise TypeError("cortex must expose its HippocampalFastMemory module")
        replay_report = self.runner.run(
            buffer,
            cortex.hippocampus,
            baseline_state.hippocampus,
            stage,
            limit=limit,
        )
        candidate_state = replace(
            baseline_state,
            hippocampus=replay_report.candidate_state,
        )
        unchanged = (
            replay_report.baseline_state_unchanged
            and candidate_state.left_router is baseline_state.left_router
            and candidate_state.right_router is baseline_state.right_router
            and candidate_state.astrocyte is baseline_state.astrocyte
        )
        return CortexSleepIntegrationReport(
            replay_report=replay_report,
            candidate_state=candidate_state,
            baseline_state_unchanged=unchanged,
        )


__all__ += ["CortexSleepIntegrationReport", "CortexSleepIntegrator"]


@dataclass(frozen=True)
class CorticalConsolidationReport:
    added_trace_ids: Tuple[str, ...]
    updated_trace_ids: Tuple[str, ...]
    skipped_trace_ids: Tuple[str, ...]
    candidate_state: object
    mean_retrieval_norm: float
    memory_count: int


class HippocampalToCorticalConsolidator:
    """Transfer hippocampal replay into a sparse cortical key/value memory.

    Each consolidated trace contributes one associative key/value slot. Existing
    slots are updated in place, so repeated sleep cycles do not duplicate the
    same episodic identity. The baseline CortexState is never mutated.
    """

    def __init__(self, learning_rate: float = 0.01):
        import math
        if not math.isfinite(float(learning_rate)) or learning_rate < 0:
            raise ValueError("learning_rate must be finite and non-negative")
        self.learning_rate = float(learning_rate)

    def consolidate(
        self, hippocampus, replay_buffer, baseline_state, *, limit: int,
        trace_ids: Optional[Sequence[str]] = None,
    ):
        import torch
        import torch.nn.functional as F
        from core.dynamic_circuits import HippocampalFastMemory
        from core.neural_state import CortexState

        if not isinstance(hippocampus, HippocampalFastMemory):
            raise TypeError("hippocampus must be a HippocampalFastMemory")
        if not isinstance(baseline_state, CortexState):
            raise TypeError("baseline_state must be a CortexState")
        if isinstance(limit, bool) or not isinstance(limit, int) or limit < 0:
            raise ValueError("limit must be a non-negative integer")
        fast_weights = baseline_state.hippocampus.fast_weights
        batch_size, hidden_dim = fast_weights.shape[0], hippocampus.hidden_dim
        if tuple(fast_weights.shape) != (batch_size, hidden_dim, hidden_dim):
            raise ValueError("hippocampal runtime state shape does not match module")

        candidate = baseline_state.clone()
        keys = candidate.cortical_memory_keys
        values = candidate.cortical_memory_values
        if keys is None:
            keys = fast_weights.new_empty((batch_size, 0, hidden_dim))
        if values is None:
            values = fast_weights.new_empty((batch_size, 0, hidden_dim))
        expected_prefix = (batch_size, len(candidate.cortical_memory_ids))
        if (
            keys.ndim != 3 or values.ndim != 3
            or tuple(keys.shape[:2]) != expected_prefix
            or tuple(values.shape[:2]) != expected_prefix
            or keys.shape[-1] != hidden_dim or values.shape[-1] != hidden_dim
        ):
            raise ValueError("cortical key/value memory does not match slot identities")
        if (
            keys.device != fast_weights.device or values.device != fast_weights.device
            or keys.dtype != fast_weights.dtype or values.dtype != fast_weights.dtype
        ):
            raise ValueError("cortical key/value memory must match hippocampal device and dtype")
        candidate.cortical_memory_keys = keys.clone()
        candidate.cortical_memory_values = values.clone()
        identities = list(candidate.cortical_memory_ids)
        if len(set(identities)) != len(identities):
            raise ValueError("cortical memory slot identities must be unique")

        memories = tuple(replay_buffer.traces())
        if trace_ids is not None:
            if len(set(trace_ids)) != len(tuple(trace_ids)):
                raise ValueError("trace_ids must be unique")
            allowed_ids = set(trace_ids)
            memories = tuple(item for item in memories if item.trace_id in allowed_ids)
        ranked = replay_buffer.selector.select(
            tuple(ReplayMemory(
                memory_id=item.trace_id,
                importance=item.importance,
                recency=item.recency,
                uncertainty=item.uncertainty,
                conflict=item.conflict,
                replay_count=item.replay_count,
                provenance=item.provenance,
            ) for item in memories),
            limit,
        )
        trace_by_id = {item.trace_id: item for item in memories}
        added, updated, skipped, retrieval_norms = [], [], [], []
        with torch.no_grad():
            for selected in ranked:
                trace = trace_by_id[selected.memory_id]
                embedding = trace.embedding.to(
                    device=fast_weights.device, dtype=fast_weights.dtype
                )
                if tuple(embedding.shape) != (batch_size, hidden_dim):
                    skipped.append(trace.trace_id)
                    continue
                key = F.normalize(hippocampus.key_proj(embedding), dim=-1)
                retrieved = hippocampus.read(embedding, candidate.hippocampus)
                value = F.normalize(retrieved, dim=-1)
                retrieval_norms.append(float(torch.linalg.vector_norm(retrieved).item()))

                if trace.trace_id in identities:
                    slot = identities.index(trace.trace_id)
                    mix = self.learning_rate * trace.importance
                    old_key = candidate.cortical_memory_keys[:, slot, :]
                    old_value = candidate.cortical_memory_values[:, slot, :]
                    candidate.cortical_memory_keys[:, slot, :] = F.normalize(
                        (1.0 - mix) * old_key + mix * key, dim=-1
                    )
                    candidate.cortical_memory_values[:, slot, :] = (
                        (1.0 - mix) * old_value + mix * value
                    )
                    updated.append(trace.trace_id)
                else:
                    candidate.cortical_memory_keys = torch.cat(
                        (candidate.cortical_memory_keys, key.unsqueeze(1)), dim=1
                    )
                    candidate.cortical_memory_values = torch.cat(
                        (candidate.cortical_memory_values, value.unsqueeze(1)), dim=1
                    )
                    identities.append(trace.trace_id)
                    added.append(trace.trace_id)

        candidate.cortical_memory_ids = tuple(identities)
        mean_norm = sum(retrieval_norms) / len(retrieval_norms) if retrieval_norms else 0.0
        return CorticalConsolidationReport(
            added_trace_ids=tuple(added),
            updated_trace_ids=tuple(updated),
            skipped_trace_ids=tuple(skipped),
            candidate_state=candidate,
            mean_retrieval_norm=mean_norm,
            memory_count=len(identities),
        )


__all__ += [
    "CorticalConsolidationReport", "HippocampalToCorticalConsolidator",
]
