"""Sleep-inspired control primitives and an adapter for the legacy consolidator.

The stage scheduler is an engineering schedule, not a physiological sleep model.
The adapter delegates actual parameter updates to evolution.sleep_consolidator.
Callers must supply a separately snapshotted candidate model/workspace; this
module cannot prove that the consolidator is isolated from the live model.
"""
from __future__ import annotations

from dataclasses import dataclass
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
            if degradation > tolerance:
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
