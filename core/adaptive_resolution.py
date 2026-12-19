"""Budget-aware planning for multi-resolution neural circuit execution.

This module selects a requested simulation tier. It does not itself change a
running circuit's neuron model or claim that tier conversion preserves biology.
"""
from __future__ import annotations

from dataclasses import dataclass
from enum import IntEnum
import math
from typing import Iterable


class ResolutionTier(IntEnum):
    MACRO = 0
    MESO = 1
    MICRO = 2


@dataclass(frozen=True)
class CircuitDemand:
    circuit_id: str
    salience: float
    prediction_error: float
    uncertainty: float
    task_criticality: float
    macro_cost: float = 1.0
    meso_cost: float = 4.0
    micro_cost: float = 16.0
    minimum_tier: ResolutionTier = ResolutionTier.MACRO
    maximum_tier: ResolutionTier = ResolutionTier.MICRO

    def __post_init__(self) -> None:
        if not isinstance(self.circuit_id, str) or not self.circuit_id.strip():
            raise ValueError("circuit_id must be a non-empty string")
        for name in ("salience", "prediction_error", "uncertainty", "task_criticality"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise TypeError(f"{name} must be numeric")
            if not math.isfinite(float(value)) or not 0.0 <= value <= 1.0:
                raise ValueError(f"{name} must be finite and in [0, 1]")
        costs = (self.macro_cost, self.meso_cost, self.micro_cost)
        if any(
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not math.isfinite(float(value))
            or value <= 0
            for value in costs
        ):
            raise ValueError("tier costs must be finite and positive")
        if not self.macro_cost <= self.meso_cost <= self.micro_cost:
            raise ValueError("tier costs must be non-decreasing")
        if not isinstance(self.minimum_tier, ResolutionTier) or not isinstance(
            self.maximum_tier, ResolutionTier
        ):
            raise TypeError("minimum_tier and maximum_tier must be ResolutionTier")
        if self.minimum_tier > self.maximum_tier:
            raise ValueError("minimum_tier cannot exceed maximum_tier")

    @property
    def priority(self) -> float:
        """A transparent heuristic, not a learned biological quantity."""
        return (
            0.25 * float(self.salience)
            + 0.30 * float(self.prediction_error)
            + 0.20 * float(self.uncertainty)
            + 0.25 * float(self.task_criticality)
        )

    def cost(self, tier: ResolutionTier) -> float:
        return {
            ResolutionTier.MACRO: float(self.macro_cost),
            ResolutionTier.MESO: float(self.meso_cost),
            ResolutionTier.MICRO: float(self.micro_cost),
        }[tier]


@dataclass(frozen=True)
class CircuitResolution:
    circuit_id: str
    tier: ResolutionTier
    priority: float
    estimated_cost: float


@dataclass(frozen=True)
class ResolutionPlan:
    decisions: tuple[CircuitResolution, ...]
    budget: float
    estimated_total_cost: float
    budget_exhausted: bool

    @property
    def by_circuit(self) -> dict[str, CircuitResolution]:
        return {item.circuit_id: item for item in self.decisions}


class AdaptiveResolutionScheduler:
    """Allocate a finite abstract compute budget to circuit resolution tiers.

    Each circuit first receives its minimum permitted tier. Remaining budget is
    spent on upgrades in descending priority order. Upgrade cost is incremental.
    Ties are broken by circuit_id, making plans reproducible across runs.
    """

    def plan(
        self,
        demands: Iterable[CircuitDemand],
        *,
        budget: float,
    ) -> ResolutionPlan:
        if isinstance(budget, bool) or not isinstance(budget, (int, float)):
            raise TypeError("budget must be numeric")
        if not math.isfinite(float(budget)) or budget < 0:
            raise ValueError("budget must be finite and non-negative")

        items = tuple(demands)
        if any(not isinstance(item, CircuitDemand) for item in items):
            raise TypeError("demands must contain CircuitDemand records")
        ids = [item.circuit_id for item in items]
        if len(ids) != len(set(ids)):
            raise ValueError("circuit_id values must be unique")

        selected = {item.circuit_id: item.minimum_tier for item in items}
        total = sum(item.cost(selected[item.circuit_id]) for item in items)
        ordered = sorted(items, key=lambda item: (-item.priority, item.circuit_id))

        for item in ordered:
            current = selected[item.circuit_id]
            while current < item.maximum_tier:
                next_tier = ResolutionTier(current + 1)
                incremental = item.cost(next_tier) - item.cost(current)
                if total + incremental > float(budget):
                    break
                selected[item.circuit_id] = next_tier
                total += incremental
                current = next_tier

        decisions = tuple(
            CircuitResolution(
                circuit_id=item.circuit_id,
                tier=selected[item.circuit_id],
                priority=item.priority,
                estimated_cost=item.cost(selected[item.circuit_id]),
            )
            for item in sorted(items, key=lambda value: value.circuit_id)
        )
        return ResolutionPlan(
            decisions=decisions,
            budget=float(budget),
            estimated_total_cost=total,
            budget_exhausted=total > float(budget),
        )
