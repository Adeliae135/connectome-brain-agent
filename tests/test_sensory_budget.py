import pytest

from perception.contracts import SensorModality
from perception.sensory_budget import (
    AdaptiveSensoryProcessingController,
    BoundedSensoryQueue,
    OverflowPolicy,
    SensoryBudgetPolicy,
)


def test_first_observation_is_processed_and_stable_input_slows_down():
    controller = AdaptiveSensoryProcessingController()
    first = controller.evaluate(
        SensorModality.SCREEN, 100, prediction_error=0.0, novelty=0.0
    )
    assert first.should_process
    assert first.recommended_interval_ns > controller.policy.initial_interval_ns

    second = controller.evaluate(
        SensorModality.SCREEN,
        100 + first.recommended_interval_ns // 2,
        prediction_error=0.0,
    )
    assert not second.should_process
    assert second.reason == "within_interval"


def test_high_error_shortens_interval_and_urgent_error_forces_processing():
    policy = SensoryBudgetPolicy(
        min_interval_ns=10,
        initial_interval_ns=100,
        max_interval_ns=1000,
        high_urgency_threshold=0.3,
        urgent_threshold=0.8,
    )
    controller = AdaptiveSensoryProcessingController(policy)
    controller.evaluate(SensorModality.CAMERA, 100, prediction_error=0.0)
    decision = controller.evaluate(
        SensorModality.CAMERA, 101, prediction_error=0.95
    )
    assert decision.should_process
    assert decision.forced
    assert decision.reason == "urgent_prediction_error"
    assert decision.recommended_interval_ns < 100


def test_modalities_keep_independent_scheduler_state():
    controller = AdaptiveSensoryProcessingController()
    screen = controller.evaluate(SensorModality.SCREEN, 10, prediction_error=0.0)
    audio = controller.evaluate(SensorModality.MICROPHONE, 10, prediction_error=0.9)
    assert screen.recommended_interval_ns > audio.recommended_interval_ns
    assert audio.should_process


def test_low_quality_observation_is_not_encoded():
    controller = AdaptiveSensoryProcessingController()
    decision = controller.evaluate(
        SensorModality.CAMERA, 100, prediction_error=1.0, quality=0.0
    )
    assert not decision.should_process
    assert decision.reason == "quality_below_floor"


def test_timestamp_regression_is_rejected_per_modality():
    controller = AdaptiveSensoryProcessingController()
    controller.evaluate(SensorModality.SCREEN, 100, prediction_error=0.0)
    with pytest.raises(ValueError):
        controller.evaluate(SensorModality.SCREEN, 99, prediction_error=0.0)
    controller.evaluate(SensorModality.MICROPHONE, 1, prediction_error=0.0)


def test_controller_rejects_invalid_scores_and_policy():
    controller = AdaptiveSensoryProcessingController()
    with pytest.raises(ValueError):
        controller.evaluate(SensorModality.SCREEN, 1, prediction_error=float("nan"))
    with pytest.raises(ValueError):
        SensoryBudgetPolicy(min_interval_ns=20, initial_interval_ns=10, max_interval_ns=30)


def test_bounded_queue_drop_oldest_is_explicit():
    queue = BoundedSensoryQueue[int](2)
    assert queue.push(1).accepted
    assert queue.push(2).accepted
    result = queue.push(3)
    assert result.accepted and result.dropped_item == 1
    assert len(queue) == 2
    assert queue.pop() == 2
    assert queue.pop() == 3
    assert queue.pop() is None
    assert queue.dropped_count == 1


def test_bounded_queue_can_reject_newest_without_losing_existing_items():
    queue = BoundedSensoryQueue[int](1, overflow=OverflowPolicy.REJECT_NEWEST)
    assert queue.push(1).accepted
    result = queue.push(2)
    assert not result.accepted
    assert queue.pop() == 1
    assert queue.rejected_count == 1


def test_queue_validates_capacity_and_overflow():
    with pytest.raises(ValueError):
        BoundedSensoryQueue(0)
    with pytest.raises(TypeError):
        BoundedSensoryQueue(2, overflow="drop_oldest")
