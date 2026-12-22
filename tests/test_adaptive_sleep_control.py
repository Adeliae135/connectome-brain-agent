import copy

import pytest

from core.sleep_runtime import SleepQualityMetrics
from evolution.adaptive_sleep_control import (
    AdaptiveReplayBudgetConfig,
    AdaptiveReplayBudgetController,
    ReplayBudgetObservation,
)


def observation(
    evaluation_id,
    *,
    baseline=None,
    candidate=None,
    protocol_id="retention-v1",
    dataset_version="holdout-2026-01",
    training=("train-a", "train-b"),
    holdout=("holdout-a", "holdout-b"),
    sample_count=64,
):
    baseline = baseline or SleepQualityMetrics(0.70, 0.65, 0.20, 0.70)
    candidate = candidate or SleepQualityMetrics(0.72, 0.68, 0.18, 0.73)
    return ReplayBudgetObservation(
        evaluation_id=evaluation_id,
        protocol_id=protocol_id,
        dataset_version=dataset_version,
        training_provenance=training,
        holdout_provenance=holdout,
        sample_count=sample_count,
        baseline=baseline,
        candidate=candidate,
    )


def test_increases_budget_only_after_repeated_independent_quality_gains():
    controller = AdaptiveReplayBudgetController(AdaptiveReplayBudgetConfig(
        initial_limit=16, minimum_limit=4, maximum_limit=32,
        adjustment_step=4, positive_evaluations_to_increase=3,
    ))
    assert controller.observe(observation("eval-1")).replay_limit == 16
    assert controller.observe(observation("eval-2")).replay_limit == 16
    decision = controller.observe(observation("eval-3"))
    assert decision.replay_limit == 20
    assert decision.changed
    assert decision.reason == "repeated_quality_gain_increased_replay_budget"


def test_decreases_budget_only_after_repeated_quality_regressions():
    controller = AdaptiveReplayBudgetController(AdaptiveReplayBudgetConfig(
        initial_limit=16, minimum_limit=4, maximum_limit=32,
        adjustment_step=4, regressions_to_decrease=2,
    ))
    degraded = SleepQualityMetrics(0.62, 0.60, 0.30, 0.62)
    assert controller.observe(observation("bad-1", candidate=degraded)).replay_limit == 16
    decision = controller.observe(observation("bad-2", candidate=degraded))
    assert decision.replay_limit == 12
    assert decision.reason == "repeated_regression_reduced_replay_budget"


def test_no_material_gain_does_not_increase_budget():
    controller = AdaptiveReplayBudgetController(AdaptiveReplayBudgetConfig(
        initial_limit=16, minimum_limit=4, maximum_limit=32,
    ))
    unchanged = SleepQualityMetrics(0.70, 0.65, 0.20, 0.70)
    for index in range(5):
        decision = controller.observe(observation(
            f"flat-{index}", candidate=unchanged,
        ))
    assert decision.replay_limit == 16
    assert decision.positive_streak == 0


def test_rejects_training_holdout_overlap_and_small_holdout():
    with pytest.raises(ValueError, match="must be disjoint"):
        observation("overlap", training=("shared",), holdout=("shared",))
    controller = AdaptiveReplayBudgetController()
    with pytest.raises(ValueError, match="below the configured minimum"):
        controller.observe(observation("small", sample_count=8))


def test_rejects_reused_evaluation_id_and_resets_streak_on_cohort_change():
    controller = AdaptiveReplayBudgetController(AdaptiveReplayBudgetConfig(
        initial_limit=16, minimum_limit=4, maximum_limit=32,
        positive_evaluations_to_increase=2,
    ))
    controller.observe(observation("first"))
    changed = controller.observe(observation(
        "second", dataset_version="holdout-2026-02",
    ))
    assert changed.replay_limit == 16
    assert changed.positive_streak == 1
    with pytest.raises(ValueError, match="already been consumed"):
        controller.observe(observation("second"))


def test_checkpoint_round_trip_and_corruption_rejection():
    controller = AdaptiveReplayBudgetController(AdaptiveReplayBudgetConfig(
        initial_limit=16, minimum_limit=4, maximum_limit=32,
    ))
    controller.observe(observation("checkpoint-1"))
    payload = controller.state_dict()
    restored = AdaptiveReplayBudgetController(controller.config)
    restored.load_state_dict(payload)
    assert restored.state_dict() == payload

    corrupted = copy.deepcopy(payload)
    corrupted["replay_limit"] = 10_000
    with pytest.raises(ValueError, match="invalid replay limit"):
        restored.load_state_dict(corrupted)


def test_rejects_invalid_controller_configuration():
    with pytest.raises(ValueError):
        AdaptiveReplayBudgetConfig(initial_limit=0)
    with pytest.raises(ValueError):
        AdaptiveReplayBudgetConfig(initial_limit=4, minimum_limit=8)


def test_history_and_checkpoint_are_deeply_isolated_from_internal_state():
    controller = AdaptiveReplayBudgetController()
    controller.observe(observation("isolated-1"))

    exposed_history = controller.history
    exposed_history[0]["improvements"].append("tampered")
    assert "tampered" not in controller.history[0]["improvements"]

    checkpoint = controller.state_dict()
    checkpoint["history"][0]["regressions"].append("tampered")
    assert "tampered" not in controller.state_dict()["history"][0]["regressions"]


def test_checkpoint_rejects_streaks_that_bypass_evidence_thresholds():
    controller = AdaptiveReplayBudgetController(AdaptiveReplayBudgetConfig(
        initial_limit=16, minimum_limit=4, maximum_limit=32,
        positive_evaluations_to_increase=3, regressions_to_decrease=2,
    ))
    payload = controller.state_dict()
    payload["positive_streak"] = 3
    with pytest.raises(ValueError, match="invalid adaptive replay streak"):
        controller.load_state_dict(payload)

    payload = controller.state_dict()
    payload["regression_streak"] = 2
    with pytest.raises(ValueError, match="invalid adaptive replay streak"):
        controller.load_state_dict(payload)
