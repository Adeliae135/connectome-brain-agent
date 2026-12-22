import copy

import pytest

from evolution.sleep_cycle_metrics import SleepCycleMetrics


def record(metrics, cycle_index, **overrides):
    values = {
        "cycle_index": cycle_index,
        "step_index": cycle_index * 10,
        "sleep_pressure": 0.7,
        "replayed_traces": 3,
        "skipped_traces": 1,
        "transfer_examples": 3,
        "transfer_optimizer_steps": 2,
        "transfer_initial_loss": 0.8,
        "transfer_final_loss": 0.4,
        "promotion_evaluated": True,
        "promoted": cycle_index % 2 == 1,
        "relative_improvement": 0.5,
        "required_improvement": 0.02,
        "promotion_evaluation_seconds": 0.03,
        "cycle_wall_seconds": 0.2,
    }
    values.update(overrides)
    metrics.record(**values)


def test_longitudinal_metrics_aggregate_replay_transfer_and_promotion_outcomes():
    metrics = SleepCycleMetrics(history_limit=4)
    record(metrics, 1, promoted=True)
    record(metrics, 2, promoted=False, replayed_traces=1, skipped_traces=1,
           relative_improvement=0.1, cycle_wall_seconds=0.4)

    summary = metrics.longitudinal_metrics()
    assert summary["cycle_count"] == 2
    assert summary["total_replayed_traces"] == 4
    assert summary["total_skipped_traces"] == 2
    assert summary["replay_success_rate"] == pytest.approx(2 / 3)
    assert summary["cortical_transfer_examples"] == 6
    assert summary["cortical_optimizer_steps"] == 4
    assert summary["promotion_evaluation_count"] == 2
    assert summary["promotion_count"] == 1
    assert summary["promotion_rate"] == pytest.approx(0.5)
    assert summary["median_relative_improvement"] == pytest.approx(0.3)
    assert summary["total_promotion_evaluation_seconds"] == pytest.approx(0.06)
    assert summary["median_cycle_wall_seconds"] == pytest.approx(0.3)


def test_history_is_bounded_and_checkpoint_round_trip_is_exact():
    metrics = SleepCycleMetrics(history_limit=2)
    record(metrics, 1)
    record(metrics, 2)
    record(metrics, 3)
    payload = metrics.state_dict()

    restored = SleepCycleMetrics(history_limit=2)
    restored.load_state_dict(payload)
    assert restored.history == metrics.history
    assert restored.longitudinal_metrics() == metrics.longitudinal_metrics()
    assert [item["cycle_index"] for item in restored.history] == [2, 3]


@pytest.mark.parametrize("mutation", [
    lambda payload: payload.update(history_limit=99),
    lambda payload: payload.update(schema_version=99),
    lambda payload: payload["history"][0].update(cycle_wall_seconds=float("nan")),
])
def test_checkpoint_rejects_incompatible_or_corrupt_history(mutation):
    metrics = SleepCycleMetrics()
    record(metrics, 1)
    payload = copy.deepcopy(metrics.state_dict())
    mutation(payload)
    with pytest.raises(ValueError):
        SleepCycleMetrics().load_state_dict(payload)


def test_rejects_non_monotonic_cycle_ids_and_invalid_promotion_flags():
    metrics = SleepCycleMetrics()
    record(metrics, 2)
    with pytest.raises(ValueError, match="strictly increasing"):
        record(metrics, 2)
    with pytest.raises(ValueError, match="without an evaluation"):
        metrics.record(
            cycle_index=3, step_index=30, sleep_pressure=0.5,
            replayed_traces=0, skipped_traces=0, promoted=True,
        )
