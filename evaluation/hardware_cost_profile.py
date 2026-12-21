"""Hardware-calibrated cost tables for Macro/Meso/Micro execution planning.

Measurements are workload- and backend-specific. Raw measured tier costs are
preserved even when their ordering is non-monotonic; optimized implementations
can make a finer tier cheaper than a coarser one.
"""
from __future__ import annotations

from dataclasses import dataclass
from enum import IntEnum
import math
from statistics import median
from typing import Iterable, Mapping


class CalibrationError(ValueError):
    """Raised when benchmark samples cannot form a trustworthy cost table."""


class ResolutionTier(IntEnum):
    MACRO = 0
    MESO = 1
    MICRO = 2


@dataclass(frozen=True)
class TierBenchmarkSample:
    tier: ResolutionTier
    backend: str
    device: str
    workload_id: str
    work_units: int
    median_seconds: float
    measured_runs: int
    peak_memory_bytes: int | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.tier, ResolutionTier):
            raise TypeError("tier must be a ResolutionTier")
        for name in ("backend", "device", "workload_id"):
            value = getattr(self, name)
            if not isinstance(value, str) or not value.strip():
                raise CalibrationError(f"{name} must be a non-empty string")
        if isinstance(self.work_units, bool) or not isinstance(self.work_units, int) or self.work_units <= 0:
            raise CalibrationError("work_units must be a positive integer")
        if isinstance(self.measured_runs, bool) or not isinstance(self.measured_runs, int) or self.measured_runs < 1:
            raise CalibrationError("measured_runs must be a positive integer")
        if isinstance(self.median_seconds, bool) or not isinstance(self.median_seconds, (int, float)):
            raise CalibrationError("median_seconds must be numeric")
        if not math.isfinite(float(self.median_seconds)) or self.median_seconds <= 0:
            raise CalibrationError("median_seconds must be finite and positive")
        if self.peak_memory_bytes is not None and (
            isinstance(self.peak_memory_bytes, bool)
            or not isinstance(self.peak_memory_bytes, int)
            or self.peak_memory_bytes < 0
        ):
            raise CalibrationError("peak_memory_bytes must be a non-negative integer or None")


@dataclass(frozen=True)
class TierCost:
    tier: ResolutionTier
    seconds_per_work_unit: float
    peak_memory_bytes: int | None
    sample_count: int
    total_measured_runs: int


@dataclass(frozen=True)
class HardwareCostProfile:
    backend: str
    device: str
    workload_id: str
    costs: Mapping[ResolutionTier, TierCost]

    @classmethod
    def from_samples(cls, samples: Iterable[TierBenchmarkSample]) -> "HardwareCostProfile":
        records = tuple(samples)
        if not records:
            raise CalibrationError("at least one benchmark sample is required")
        identity = {(x.backend, x.device, x.workload_id) for x in records}
        if len(identity) != 1:
            raise CalibrationError("all samples must share backend, device, and workload_id")

        rates: dict[ResolutionTier, list[float]] = {tier: [] for tier in ResolutionTier}
        memories: dict[ResolutionTier, list[int]] = {tier: [] for tier in ResolutionTier}
        run_counts: dict[ResolutionTier, int] = {tier: 0 for tier in ResolutionTier}
        for item in records:
            rates[item.tier].append(float(item.median_seconds) / item.work_units)
            if item.peak_memory_bytes is not None:
                memories[item.tier].append(item.peak_memory_bytes)
            run_counts[item.tier] += item.measured_runs

        missing = [tier.name for tier, values in rates.items() if not values]
        if missing:
            raise CalibrationError("missing tier measurements: " + ", ".join(missing))

        costs = {
            tier: TierCost(
                tier=tier,
                seconds_per_work_unit=median(values),
                peak_memory_bytes=max(memories[tier]) if memories[tier] else None,
                sample_count=len(values),
                total_measured_runs=run_counts[tier],
            )
            for tier, values in rates.items()
        }
        backend, device, workload_id = next(iter(identity))
        return cls(backend, device, workload_id, costs)

    @property
    def is_monotonic(self) -> bool:
        """Whether measured per-unit latency rises with nominal resolution."""
        ordered = [self.costs[tier].seconds_per_work_unit for tier in ResolutionTier]
        return ordered[0] <= ordered[1] <= ordered[2]

    @property
    def measured_cost_order(self) -> tuple[ResolutionTier, ...]:
        """Tiers ordered by measured per-unit latency, cheapest first."""
        return tuple(sorted(
            ResolutionTier,
            key=lambda tier: (self.costs[tier].seconds_per_work_unit, int(tier)),
        ))

    def estimate_seconds(self, tier: ResolutionTier, work_units: int) -> float:
        if not isinstance(tier, ResolutionTier):
            raise TypeError("tier must be a ResolutionTier")
        if isinstance(work_units, bool) or not isinstance(work_units, int) or work_units <= 0:
            raise ValueError("work_units must be a positive integer")
        return self.costs[tier].seconds_per_work_unit * work_units

    def scheduler_costs(self, work_units: int) -> dict[str, float]:
        """Return measured costs keyed for CircuitDemand; values are seconds."""
        return {
            "macro_cost": self.estimate_seconds(ResolutionTier.MACRO, work_units),
            "meso_cost": self.estimate_seconds(ResolutionTier.MESO, work_units),
            "micro_cost": self.estimate_seconds(ResolutionTier.MICRO, work_units),
        }

    def to_dict(self) -> dict[str, object]:
        return {
            "backend": self.backend,
            "device": self.device,
            "workload_id": self.workload_id,
            "is_monotonic": self.is_monotonic,
            "measured_cost_order": [tier.name.lower() for tier in self.measured_cost_order],
            "costs": {
                tier.name.lower(): {
                    "seconds_per_work_unit": cost.seconds_per_work_unit,
                    "peak_memory_bytes": cost.peak_memory_bytes,
                    "sample_count": cost.sample_count,
                    "total_measured_runs": cost.total_measured_runs,
                }
                for tier, cost in self.costs.items()
            },
        }
