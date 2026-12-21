"""Adaptive sensory compute allocation and bounded buffering.

This controller gates expensive encoding/processing of observations that have
already been captured. It exposes a recommended interval for capture adapters,
but does not itself change device capture rates or perform asynchronous I/O.
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from enum import Enum
import math
from typing import Deque, Generic, TypeVar

from .contracts import SensorModality


@dataclass(frozen=True, slots=True)
class SensoryBudgetPolicy:
    """Per-modality compute scheduling policy.

    High prediction error or novelty shortens the interval; stable observations
    lengthen it. All thresholds are engineering controls requiring calibration.
    """

    min_interval_ns: int = 10_000_000
    initial_interval_ns: int = 100_000_000
    max_interval_ns: int = 1_000_000_000
    low_urgency_threshold: float = 0.05
    high_urgency_threshold: float = 0.35
    urgent_threshold: float = 0.8
    quality_floor: float = 0.05
    interval_increase_factor: float = 1.5
    interval_decrease_factor: float = 2.0

    def __post_init__(self) -> None:
        values = (self.min_interval_ns, self.initial_interval_ns, self.max_interval_ns)
        if any(isinstance(value, bool) or not isinstance(value, int) or value <= 0 for value in values):
            raise ValueError("intervals must be positive integers")
        if not self.min_interval_ns <= self.initial_interval_ns <= self.max_interval_ns:
            raise ValueError("intervals must satisfy min <= initial <= max")
        for name in ("low_urgency_threshold", "high_urgency_threshold", "urgent_threshold", "quality_floor"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or not 0 <= value <= 1:
                raise ValueError(f"{name} must be finite and in [0, 1]")
        if self.low_urgency_threshold >= self.high_urgency_threshold:
            raise ValueError("low urgency threshold must be below high urgency threshold")
        for name in ("interval_increase_factor", "interval_decrease_factor"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 1:
                raise ValueError(f"{name} must be finite and greater than 1")


@dataclass(frozen=True, slots=True)
class SensoryProcessingDecision:
    modality: SensorModality
    timestamp_ns: int
    should_process: bool
    recommended_interval_ns: int
    urgency: float
    forced: bool
    reason: str


class AdaptiveSensoryProcessingController:
    """Allocate encoding compute according to per-modality prediction error.

    Each modality has independent timing state. Timestamps must be monotonic
    within a modality; clocks from different devices are not compared here.
    """

    def __init__(self, policy: SensoryBudgetPolicy | None = None) -> None:
        self.policy = policy or SensoryBudgetPolicy()
        self._intervals: dict[SensorModality, int] = {}
        self._last_processed: dict[SensorModality, int] = {}
        self._last_observed: dict[SensorModality, int] = {}

    @staticmethod
    def _score(name: str, value: float) -> float:
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise TypeError(f"{name} must be numeric")
        if not math.isfinite(value) or not 0 <= value <= 1:
            raise ValueError(f"{name} must be finite and in [0, 1]")
        return float(value)

    def evaluate(
        self,
        modality: SensorModality,
        timestamp_ns: int,
        *,
        prediction_error: float,
        novelty: float = 0.0,
        quality: float = 1.0,
    ) -> SensoryProcessingDecision:
        if not isinstance(modality, SensorModality):
            raise TypeError("modality must be a SensorModality")
        if isinstance(timestamp_ns, bool) or not isinstance(timestamp_ns, int) or timestamp_ns < 0:
            raise ValueError("timestamp_ns must be a non-negative integer")
        error = self._score("prediction_error", prediction_error)
        novelty_score = self._score("novelty", novelty)
        quality_score = self._score("quality", quality)
        previous_observation = self._last_observed.get(modality)
        if previous_observation is not None and timestamp_ns < previous_observation:
            raise ValueError("timestamps must be monotonic within each modality")
        self._last_observed[modality] = timestamp_ns

        urgency = max(error, novelty_score)
        interval = self._intervals.get(modality, self.policy.initial_interval_ns)
        if urgency >= self.policy.high_urgency_threshold:
            interval = max(
                self.policy.min_interval_ns,
                int(interval / self.policy.interval_decrease_factor),
            )
        elif urgency <= self.policy.low_urgency_threshold:
            interval = min(
                self.policy.max_interval_ns,
                int(interval * self.policy.interval_increase_factor),
            )
        self._intervals[modality] = interval

        if quality_score < self.policy.quality_floor:
            return SensoryProcessingDecision(
                modality, timestamp_ns, False, interval, urgency, False, "quality_below_floor"
            )

        last_processed = self._last_processed.get(modality)
        due = last_processed is None or timestamp_ns - last_processed >= interval
        forced = urgency >= self.policy.urgent_threshold and not due
        should_process = due or forced
        if should_process:
            self._last_processed[modality] = timestamp_ns
        reason = "urgent_prediction_error" if forced else ("interval_elapsed" if due else "within_interval")
        return SensoryProcessingDecision(
            modality, timestamp_ns, should_process, interval, urgency, forced, reason
        )

    def reset(self, modality: SensorModality | None = None) -> None:
        """Reset one modality or all scheduler state."""
        if modality is not None and not isinstance(modality, SensorModality):
            raise TypeError("modality must be a SensorModality or None")
        if modality is None:
            self._intervals.clear()
            self._last_processed.clear()
            self._last_observed.clear()
        else:
            self._intervals.pop(modality, None)
            self._last_processed.pop(modality, None)
            self._last_observed.pop(modality, None)


class OverflowPolicy(str, Enum):
    DROP_OLDEST = "drop_oldest"
    REJECT_NEWEST = "reject_newest"


T = TypeVar("T")


@dataclass(frozen=True, slots=True)
class QueuePushResult(Generic[T]):
    accepted: bool
    dropped_item: T | None = None


class BoundedSensoryQueue(Generic[T]):
    """Thread-confined bounded FIFO with explicit overflow semantics."""

    def __init__(self, capacity: int, *, overflow: OverflowPolicy = OverflowPolicy.DROP_OLDEST) -> None:
        if isinstance(capacity, bool) or not isinstance(capacity, int) or capacity <= 0:
            raise ValueError("capacity must be a positive integer")
        if not isinstance(overflow, OverflowPolicy):
            raise TypeError("overflow must be an OverflowPolicy")
        self.capacity = capacity
        self.overflow = overflow
        self._items: Deque[T] = deque()
        self.dropped_count = 0
        self.rejected_count = 0

    def push(self, item: T) -> QueuePushResult[T]:
        if len(self._items) >= self.capacity:
            if self.overflow is OverflowPolicy.REJECT_NEWEST:
                self.rejected_count += 1
                return QueuePushResult(False)
            dropped = self._items.popleft()
            self._items.append(item)
            self.dropped_count += 1
            return QueuePushResult(True, dropped)
        self._items.append(item)
        return QueuePushResult(True)

    def pop(self) -> T | None:
        return self._items.popleft() if self._items else None

    def clear(self) -> tuple[T, ...]:
        removed = tuple(self._items)
        self._items.clear()
        return removed

    def __len__(self) -> int:
        return len(self._items)

    @property
    def is_full(self) -> bool:
        return len(self._items) >= self.capacity


__all__ = [
    "AdaptiveSensoryProcessingController",
    "BoundedSensoryQueue",
    "OverflowPolicy",
    "QueuePushResult",
    "SensoryBudgetPolicy",
    "SensoryProcessingDecision",
]
