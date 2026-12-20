"""Constraint-aware evaluation and Pareto selection for neural architecture evolution.

This module does not mutate or train models. It provides reproducible
evaluation records and candidate selection without conflating biological
fidelity, cognitive quality, and execution cost.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Optional, Tuple


@dataclass(frozen=True)
class EvolutionMetrics:
    """Measured metrics for one candidate under one evaluation protocol."""
    cognitive_score: float
    biological_fidelity: float
    stability_score: float
    latency_ms: float
    operation_count: float
    peak_memory_bytes: float
    energy_joules: Optional[float] = None

    def __post_init__(self) -> None:
        for name in ("cognitive_score", "biological_fidelity", "stability_score"):
            value = getattr(self, name)
            if not math.isfinite(value) or not 0.0 <= value <= 1.0:
                raise ValueError(f"{name} must be finite and within [0, 1]")
        for name in ("latency_ms", "operation_count", "peak_memory_bytes"):
            value = getattr(self, name)
            if not math.isfinite(value) or value < 0.0:
                raise ValueError(f"{name} must be finite and non-negative")
        if self.energy_joules is not None:
            if not math.isfinite(self.energy_joules) or self.energy_joules < 0.0:
                raise ValueError("energy_joules must be finite and non-negative")


@dataclass(frozen=True)
class EvolutionConstraints:
    """Hard quality floors that efficiency optimization may not violate."""
    min_cognitive_score: float = 0.0
    min_biological_fidelity: float = 0.0
    min_stability_score: float = 0.0

    def __post_init__(self) -> None:
        for name in ("min_cognitive_score", "min_biological_fidelity", "min_stability_score"):
            value = getattr(self, name)
            if not math.isfinite(value) or not 0.0 <= value <= 1.0:
                raise ValueError(f"{name} must be finite and within [0, 1]")

    def accepts(self, metrics: EvolutionMetrics) -> bool:
        return (
            metrics.cognitive_score >= self.min_cognitive_score
            and metrics.biological_fidelity >= self.min_biological_fidelity
            and metrics.stability_score >= self.min_stability_score
        )


@dataclass(frozen=True)
class EvolutionCandidate:
    """Immutable evaluation result with generation lineage and protocol identity."""
    candidate_id: str
    generation: int
    evaluation_suite_id: str
    environment_fingerprint: str
    metrics: EvolutionMetrics
    parent_ids: Tuple[str, ...] = field(default_factory=tuple)
    source_revision: Optional[str] = None

    def __post_init__(self) -> None:
        if not self.candidate_id.strip():
            raise ValueError("candidate_id must not be empty")
        if self.generation < 0:
            raise ValueError("generation must be non-negative")
        if not self.evaluation_suite_id.strip():
            raise ValueError("evaluation_suite_id must not be empty")
        if not self.environment_fingerprint.strip():
            raise ValueError("environment_fingerprint must not be empty")
        if self.candidate_id in self.parent_ids:
            raise ValueError("candidate cannot be its own parent")


class EvolutionArchive:
    """Comparable-candidate archive with constrained Pareto selection."""

    def __init__(self, constraints: EvolutionConstraints) -> None:
        self.constraints = constraints
        self._candidates: dict[str, EvolutionCandidate] = {}

    @property
    def candidates(self) -> Tuple[EvolutionCandidate, ...]:
        return tuple(self._candidates.values())

    def add(self, candidate: EvolutionCandidate) -> None:
        if candidate.candidate_id in self._candidates:
            raise ValueError(f"duplicate candidate_id: {candidate.candidate_id}")
        if self._candidates:
            reference = next(iter(self._candidates.values()))
            if candidate.evaluation_suite_id != reference.evaluation_suite_id:
                raise ValueError("candidate evaluation_suite_id does not match archive")
            if candidate.environment_fingerprint != reference.environment_fingerprint:
                raise ValueError("candidate environment_fingerprint does not match archive")
            if (candidate.metrics.energy_joules is None) != (reference.metrics.energy_joules is None):
                raise ValueError("energy_joules availability must match within an archive")
        self._candidates[candidate.candidate_id] = candidate

    def feasible_candidates(self) -> Tuple[EvolutionCandidate, ...]:
        return tuple(
            item for item in self._candidates.values()
            if self.constraints.accepts(item.metrics)
        )

    @staticmethod
    def _objective_values(metrics: EvolutionMetrics) -> Tuple[float, ...]:
        values = (
            -metrics.cognitive_score,
            -metrics.biological_fidelity,
            -metrics.stability_score,
            metrics.latency_ms,
            metrics.operation_count,
            metrics.peak_memory_bytes,
        )
        if metrics.energy_joules is not None:
            values += (metrics.energy_joules,)
        return values

    @classmethod
    def _dominates(cls, left: EvolutionCandidate, right: EvolutionCandidate) -> bool:
        left_values = cls._objective_values(left.metrics)
        right_values = cls._objective_values(right.metrics)
        return (
            all(a <= b for a, b in zip(left_values, right_values))
            and any(a < b for a, b in zip(left_values, right_values))
        )

    def pareto_front(self) -> Tuple[EvolutionCandidate, ...]:
        feasible = self.feasible_candidates()
        front = [
            candidate for candidate in feasible
            if not any(
                other.candidate_id != candidate.candidate_id
                and self._dominates(other, candidate)
                for other in feasible
            )
        ]
        return tuple(sorted(front, key=lambda item: (item.generation, item.candidate_id)))

    def select_elites(self, count: int) -> Tuple[EvolutionCandidate, ...]:
        """Return up to count non-dominated candidates in deterministic order."""
        if count < 0:
            raise ValueError("count must be non-negative")
        return self.pareto_front()[:count]


__all__ = [
    "EvolutionMetrics",
    "EvolutionConstraints",
    "EvolutionCandidate",
    "EvolutionArchive",
]
