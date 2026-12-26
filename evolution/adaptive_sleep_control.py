"""Evidence-gated adaptive replay-budget control.

Only independent, provenance-disjoint holdout evaluations can influence the
budget. This controller does not alter sleep frequency or mutate model state.
"""
from __future__ import annotations

from copy import deepcopy
from dataclasses import asdict, dataclass
from typing import Any, Mapping, Optional, Tuple

from core.memory.sleep_runtime import SleepEvaluationPolicy, SleepQualityMetrics


@dataclass(frozen=True)
class AdaptiveReplayBudgetConfig:
    initial_limit: int = 32
    minimum_limit: int = 1
    maximum_limit: int = 128
    adjustment_step: int = 4
    minimum_sample_count: int = 32
    positive_evaluations_to_increase: int = 3
    regressions_to_decrease: int = 2
    history_limit: int = 128
    improvement_epsilon: float = 0.005
    retention_tolerance: float = 0.01
    generalization_tolerance: float = 0.01
    interference_tolerance: float = 0.01
    calibration_tolerance: float = 0.01

    def __post_init__(self) -> None:
        integer_fields = (
            "initial_limit", "minimum_limit", "maximum_limit",
            "adjustment_step", "minimum_sample_count",
            "positive_evaluations_to_increase", "regressions_to_decrease",
            "history_limit",
        )
        for name in integer_fields:
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise ValueError(f"{name} must be a positive integer")
        if self.minimum_limit > self.initial_limit or self.initial_limit > self.maximum_limit:
            raise ValueError("replay limits must satisfy minimum <= initial <= maximum")
        if self.adjustment_step > self.maximum_limit - self.minimum_limit:
            raise ValueError("adjustment_step exceeds the replay-limit range")
        if not 0.0 <= self.improvement_epsilon < 1.0:
            raise ValueError("improvement_epsilon must be within [0, 1)")
        for name in (
            "retention_tolerance", "generalization_tolerance",
            "interference_tolerance", "calibration_tolerance",
        ):
            value = getattr(self, name)
            if value < 0 or value != value or value == float("inf"):
                raise ValueError(f"{name} must be finite and non-negative")


@dataclass(frozen=True)
class ReplayBudgetObservation:
    evaluation_id: str
    protocol_id: str
    dataset_version: str
    training_provenance: Tuple[str, ...]
    holdout_provenance: Tuple[str, ...]
    sample_count: int
    baseline: SleepQualityMetrics
    candidate: SleepQualityMetrics

    def __post_init__(self) -> None:
        for name in ("evaluation_id", "protocol_id", "dataset_version"):
            value = getattr(self, name)
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"{name} must be a non-empty string")
        for name in ("training_provenance", "holdout_provenance"):
            values = getattr(self, name)
            if not isinstance(values, tuple) or not values:
                raise ValueError(f"{name} must be a non-empty tuple")
            if any(not isinstance(item, str) or not item.strip() for item in values):
                raise ValueError(f"{name} entries must be non-empty strings")
            if len(values) != len(set(values)):
                raise ValueError(f"{name} entries must be unique")
        if set(self.training_provenance).intersection(self.holdout_provenance):
            raise ValueError("training and holdout provenance must be disjoint")
        if (
            isinstance(self.sample_count, bool)
            or not isinstance(self.sample_count, int)
            or self.sample_count < 1
        ):
            raise ValueError("sample_count must be a positive integer")
        if not isinstance(self.baseline, SleepQualityMetrics) or not isinstance(
            self.candidate, SleepQualityMetrics
        ):
            raise TypeError("baseline and candidate must be SleepQualityMetrics")


@dataclass(frozen=True)
class ReplayBudgetDecision:
    previous_limit: int
    replay_limit: int
    changed: bool
    accepted: bool
    regressions: Tuple[str, ...]
    reason: str
    positive_streak: int
    regression_streak: int


class AdaptiveReplayBudgetController:
    """Adjust replay count conservatively from independent quality evaluations.

    Three consecutive accepted evaluations with measurable quality gains are
    required to increase the budget. Two consecutive rejected evaluations are
    required to decrease it. Protocol or dataset-version changes reset streaks.
    """

    SCHEMA_VERSION = 1

    def __init__(self, config: AdaptiveReplayBudgetConfig = AdaptiveReplayBudgetConfig()):
        self.config = config
        self.replay_limit = config.initial_limit
        self.positive_streak = 0
        self.regression_streak = 0
        self._cohort: Optional[Tuple[str, str]] = None
        self._history: list[dict[str, Any]] = []
        self._seen_evaluation_ids: set[str] = set()
        self._evaluation_policy = SleepEvaluationPolicy(
            retention_tolerance=config.retention_tolerance,
            generalization_tolerance=config.generalization_tolerance,
            interference_tolerance=config.interference_tolerance,
            calibration_tolerance=config.calibration_tolerance,
        )

    @property
    def history(self) -> Tuple[dict[str, Any], ...]:
        return tuple(deepcopy(item) for item in self._history)

    def observe(self, observation: ReplayBudgetObservation) -> ReplayBudgetDecision:
        if not isinstance(observation, ReplayBudgetObservation):
            raise TypeError("observation must be a ReplayBudgetObservation")
        if observation.sample_count < self.config.minimum_sample_count:
            raise ValueError("holdout sample_count is below the configured minimum")
        if observation.evaluation_id in self._seen_evaluation_ids:
            raise ValueError("evaluation_id has already been consumed")

        cohort = (observation.protocol_id, observation.dataset_version)
        cohort_changed = self._cohort is not None and cohort != self._cohort
        if cohort_changed:
            self.positive_streak = 0
            self.regression_streak = 0
        self._cohort = cohort

        evaluation = self._evaluation_policy.evaluate(
            observation.baseline, observation.candidate, observation.evaluation_id
        )
        baseline, candidate = observation.baseline, observation.candidate
        epsilon = self.config.improvement_epsilon
        improvements = []
        if candidate.retention - baseline.retention > epsilon:
            improvements.append("retention")
        if candidate.generalization - baseline.generalization > epsilon:
            improvements.append("generalization")
        if baseline.interference - candidate.interference > epsilon:
            improvements.append("interference")
        if candidate.predictive_calibration - baseline.predictive_calibration > epsilon:
            improvements.append("predictive_calibration")

        previous = self.replay_limit
        reason = "quality_within_tolerance_without_material_gain"
        if not evaluation.accepted:
            self.positive_streak = 0
            self.regression_streak += 1
            reason = "quality_regression_observed"
            if self.regression_streak >= self.config.regressions_to_decrease:
                self.replay_limit = max(
                    self.config.minimum_limit,
                    self.replay_limit - self.config.adjustment_step,
                )
                self.regression_streak = 0
                reason = "repeated_regression_reduced_replay_budget"
        elif improvements:
            self.regression_streak = 0
            self.positive_streak += 1
            reason = "positive_quality_signal_accumulating"
            if self.positive_streak >= self.config.positive_evaluations_to_increase:
                self.replay_limit = min(
                    self.config.maximum_limit,
                    self.replay_limit + self.config.adjustment_step,
                )
                self.positive_streak = 0
                reason = "repeated_quality_gain_increased_replay_budget"
        else:
            self.positive_streak = 0
            self.regression_streak = 0

        record = {
            "evaluation_id": observation.evaluation_id,
            "protocol_id": observation.protocol_id,
            "dataset_version": observation.dataset_version,
            "sample_count": observation.sample_count,
            "accepted": evaluation.accepted,
            "regressions": list(evaluation.regressions),
            "improvements": improvements,
            "previous_limit": previous,
            "replay_limit": self.replay_limit,
            "reason": reason,
        }
        self._history.append(record)
        self._history = self._history[-self.config.history_limit:]
        self._seen_evaluation_ids.add(observation.evaluation_id)
        retained_ids = {item["evaluation_id"] for item in self._history}
        self._seen_evaluation_ids.intersection_update(retained_ids)
        return ReplayBudgetDecision(
            previous_limit=previous,
            replay_limit=self.replay_limit,
            changed=previous != self.replay_limit,
            accepted=evaluation.accepted,
            regressions=evaluation.regressions,
            reason=reason,
            positive_streak=self.positive_streak,
            regression_streak=self.regression_streak,
        )

    def state_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.SCHEMA_VERSION,
            "config": asdict(self.config),
            "replay_limit": self.replay_limit,
            "positive_streak": self.positive_streak,
            "regression_streak": self.regression_streak,
            "cohort": self._cohort,
            "history": deepcopy(self._history),
        }

    def load_state_dict(self, payload: Mapping[str, Any]) -> None:
        if not isinstance(payload, Mapping) or payload.get("schema_version") != self.SCHEMA_VERSION:
            raise ValueError("unsupported adaptive replay budget checkpoint schema")
        if payload.get("config") != asdict(self.config):
            raise ValueError("adaptive replay budget configuration mismatch")
        limit = payload.get("replay_limit")
        if isinstance(limit, bool) or not isinstance(limit, int) or not (
            self.config.minimum_limit <= limit <= self.config.maximum_limit
        ):
            raise ValueError("invalid replay limit in checkpoint")
        positive = payload.get("positive_streak")
        regression = payload.get("regression_streak")
        if (
            isinstance(positive, bool) or not isinstance(positive, int)
            or not 0 <= positive < self.config.positive_evaluations_to_increase
            or isinstance(regression, bool) or not isinstance(regression, int)
            or not 0 <= regression < self.config.regressions_to_decrease
            or (positive and regression)
        ):
            raise ValueError("invalid adaptive replay streak in checkpoint")
        cohort = payload.get("cohort")
        if cohort is not None and (
            not isinstance(cohort, (tuple, list)) or len(cohort) != 2
            or any(not isinstance(item, str) or not item for item in cohort)
        ):
            raise ValueError("invalid evaluation cohort in checkpoint")
        history = payload.get("history")
        if not isinstance(history, list) or len(history) > self.config.history_limit:
            raise ValueError("invalid adaptive replay history")
        ids = []
        required_history_fields = {
            "evaluation_id", "protocol_id", "dataset_version", "sample_count",
            "accepted", "regressions", "improvements", "previous_limit",
            "replay_limit", "reason",
        }
        for item in history:
            if (
                not isinstance(item, Mapping)
                or not required_history_fields.issubset(item)
                or any(not isinstance(item.get(key), str) or not item[key].strip()
                       for key in ("evaluation_id", "protocol_id", "dataset_version", "reason"))
                or isinstance(item.get("sample_count"), bool)
                or not isinstance(item.get("sample_count"), int)
                or item["sample_count"] < self.config.minimum_sample_count
                or not isinstance(item.get("accepted"), bool)
                or not isinstance(item.get("regressions"), list)
                or not all(isinstance(value, str) for value in item["regressions"])
                or not isinstance(item.get("improvements"), list)
                or not all(isinstance(value, str) for value in item["improvements"])
                or any(
                    isinstance(item.get(key), bool)
                    or not isinstance(item.get(key), int)
                    or not self.config.minimum_limit <= item[key] <= self.config.maximum_limit
                    for key in ("previous_limit", "replay_limit")
                )
            ):
                raise ValueError("invalid adaptive replay history record")
            ids.append(item["evaluation_id"])
        if len(ids) != len(set(ids)):
            raise ValueError("duplicate evaluation IDs in checkpoint")
        self.replay_limit = limit
        self.positive_streak = positive
        self.regression_streak = regression
        self._cohort = None if cohort is None else tuple(cohort)
        self._history = deepcopy(history)
        self._seen_evaluation_ids = set(ids)


__all__ = [
    "AdaptiveReplayBudgetConfig",
    "ReplayBudgetObservation",
    "ReplayBudgetDecision",
    "AdaptiveReplayBudgetController",
]
