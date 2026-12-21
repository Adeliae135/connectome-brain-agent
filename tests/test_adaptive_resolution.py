import pytest

from core.adaptive_resolution import (
    AdaptiveResolutionScheduler,
    CircuitDemand,
    ResolutionTier,
)


def demand(circuit_id, *, criticality=0.0, salience=0.0, minimum=ResolutionTier.MACRO):
    return CircuitDemand(
        circuit_id=circuit_id,
        salience=salience,
        prediction_error=0.0,
        uncertainty=0.0,
        task_criticality=criticality,
        minimum_tier=minimum,
    )


def test_budget_prioritizes_high_value_circuits_and_is_deterministic():
    scheduler = AdaptiveResolutionScheduler()
    demands = [
        demand("low", criticality=0.1),
        demand("high", criticality=1.0),
    ]
    first = scheduler.plan(demands, budget=5.0)
    second = scheduler.plan(reversed(demands), budget=5.0)

    assert first == second
    assert first.by_circuit["high"].tier == ResolutionTier.MESO
    assert first.by_circuit["low"].tier == ResolutionTier.MACRO
    assert first.estimated_total_cost == 5.0


def test_minimum_tiers_are_reserved_before_any_upgrades():
    scheduler = AdaptiveResolutionScheduler()
    demands = [
        demand("a", minimum=ResolutionTier.MESO),
        demand("b", minimum=ResolutionTier.MESO),
    ]
    plan = scheduler.plan(demands, budget=8.0)
    assert all(item.tier == ResolutionTier.MESO for item in plan.decisions)
    assert plan.estimated_total_cost == 8.0


def test_micro_tier_is_selected_only_when_budget_allows():
    scheduler = AdaptiveResolutionScheduler()
    plan = scheduler.plan([demand("focus", criticality=1.0)], budget=16.0)
    assert plan.by_circuit["focus"].tier == ResolutionTier.MICRO
    assert plan.estimated_total_cost == 16.0


def test_insufficient_budget_for_minimum_tiers_is_reported_not_hidden():
    scheduler = AdaptiveResolutionScheduler()
    plan = scheduler.plan(
        [demand("a", minimum=ResolutionTier.MESO), demand("b")],
        budget=4.0,
    )
    assert plan.estimated_total_cost == 5.0
    assert plan.budget_exhausted


def test_rejects_duplicate_ids_and_invalid_budget():
    scheduler = AdaptiveResolutionScheduler()
    with pytest.raises(ValueError, match="unique"):
        scheduler.plan([demand("same"), demand("same")], budget=10)
    with pytest.raises(ValueError, match="finite"):
        scheduler.plan([], budget=float("inf"))


def test_demand_validates_scores_and_positive_costs_without_order_constraint():
    with pytest.raises(ValueError, match="\[0, 1\]"):
        CircuitDemand("bad", 2, 0, 0, 0)
    with pytest.raises(ValueError, match="finite and positive"):
        CircuitDemand("bad-cost", 0, 0, 0, 0, 0, 2, 8)


def test_scheduler_can_choose_a_cheaper_higher_resolution_tier():
    scheduler = AdaptiveResolutionScheduler()
    item = CircuitDemand(
        "optimized-micro", 1, 0, 0, 1,
        macro_cost=10.0, meso_cost=14.0, micro_cost=7.0,
    )
    plan = scheduler.plan([item], budget=7.0)
    assert plan.by_circuit["optimized-micro"].tier == ResolutionTier.MICRO
    assert plan.by_circuit["optimized-micro"].estimated_cost == 7.0
    assert plan.estimated_total_cost == 7.0
    assert not plan.budget_exhausted


def test_scheduler_can_skip_an_unaffordable_intermediate_tier():
    scheduler = AdaptiveResolutionScheduler()
    item = CircuitDemand(
        "micro-cheaper-than-meso", 1, 0, 0, 1,
        macro_cost=2.0, meso_cost=20.0, micro_cost=5.0,
    )
    plan = scheduler.plan([item], budget=5.0)
    assert plan.by_circuit[item.circuit_id].tier == ResolutionTier.MICRO
    assert plan.estimated_total_cost == 5.0
