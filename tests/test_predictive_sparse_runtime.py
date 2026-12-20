import pytest
import torch

from core.predictive_sparse_runtime import (
    PredictiveSparseConfig,
    PredictiveSparseRuntime,
    PredictiveSparseRuntimeError,
    PredictiveSparseState,
)


def test_routes_only_features_with_large_normalized_prediction_error():
    runtime = PredictiveSparseRuntime(PredictiveSparseConfig(threshold=1.0))
    state = runtime.initial_state(1, 4)
    actual = torch.tensor([[0.0, 2.0, 0.2, 5.0]])
    predicted = torch.zeros_like(actual)
    uncertainty = torch.tensor([[1.0, 1.0, 1.0, 10.0]])

    next_state, result = runtime.step(
        actual, predicted, state, step_index=0, uncertainty=uncertainty
    )

    assert result.active_indices.tolist() == [[0, 1]]
    assert result.active_prediction_error.tolist() == [2.0]
    assert result.active_scores.tolist() == [2.0]
    assert result.active_count == 1
    assert result.total_features == 4
    assert result.active_fraction == 0.25
    assert next_state.logical_step == 0


def test_hysteresis_prevents_small_threshold_fluctuation():
    runtime = PredictiveSparseRuntime(
        PredictiveSparseConfig(threshold=1.0, hysteresis_ratio=0.5)
    )
    state = runtime.initial_state(1, 1)

    state, first = runtime.step(
        torch.tensor([[1.1]]), torch.zeros((1, 1)), state, step_index=0
    )
    state, second = runtime.step(
        torch.tensor([[0.6]]), torch.zeros((1, 1)), state, step_index=1
    )
    state, third = runtime.step(
        torch.tensor([[0.4]]), torch.zeros((1, 1)), state, step_index=2
    )

    assert first.active_mask.item()
    assert second.active_mask.item()
    assert not third.active_mask.item()


def test_ema_smoothing_and_salience_are_applied_before_routing():
    runtime = PredictiveSparseRuntime(
        PredictiveSparseConfig(threshold=1.0, ema_decay=0.5)
    )
    state = runtime.initial_state(1, 2)
    actual = torch.tensor([[2.0, 0.5]])
    predicted = torch.zeros_like(actual)
    salience = torch.tensor([[0.5, 3.0]])

    state, first = runtime.step(
        actual, predicted, state, step_index=0, salience=salience
    )
    assert first.scores.tolist() == [[0.5, 0.75]]
    assert first.active_count == 0

    _, second = runtime.step(
        actual, predicted, state, step_index=1, salience=salience
    )
    assert second.scores.tolist() == [[0.75, 1.125]]
    assert second.active_indices.tolist() == [[0, 1]]


def test_per_batch_budget_and_mandatory_features():
    runtime = PredictiveSparseRuntime(
        PredictiveSparseConfig(threshold=0.1, max_active_features_per_batch=2)
    )
    state = runtime.initial_state(2, 4)
    actual = torch.tensor([[4.0, 3.0, 2.0, 1.0], [1.0, 2.0, 3.0, 4.0]])
    mandatory = torch.tensor([[False, False, True, False], [False, False, False, True]])

    _, result = runtime.step(
        actual, torch.zeros_like(actual), state, step_index=0,
        mandatory_mask=mandatory,
    )

    assert result.active_mask.sum(dim=1).tolist() == [2, 2]
    assert result.active_mask[0, 2]
    assert result.active_mask[1, 3]
    assert result.active_mask[0, 0]
    assert result.active_mask[1, 2]


def test_mandatory_features_cannot_exceed_hard_budget():
    runtime = PredictiveSparseRuntime(
        PredictiveSparseConfig(max_active_features_per_batch=1)
    )
    state = runtime.initial_state(1, 3)
    mandatory = torch.tensor([[True, True, False]])

    with pytest.raises(PredictiveSparseRuntimeError, match="mandatory feature count"):
        runtime.step(
            torch.ones((1, 3)), torch.zeros((1, 3)), state, step_index=0,
            mandatory_mask=mandatory,
        )


def test_checkpoint_round_trip_preserves_hysteresis_state():
    runtime = PredictiveSparseRuntime(
        PredictiveSparseConfig(threshold=1.0, hysteresis_ratio=0.6, ema_decay=0.2)
    )
    state = runtime.initial_state(1, 2)
    state, _ = runtime.step(
        torch.tensor([[1.5, 0.0]]), torch.zeros((1, 2)), state, step_index=0
    )
    sections = state.to_sections()
    restored = PredictiveSparseState.from_sections(
        sections, expected_config_fingerprint=runtime.config_fingerprint
    )

    assert restored.logical_step == state.logical_step
    assert torch.equal(restored.previous_active, state.previous_active)
    assert torch.equal(restored.score_ema, state.score_ema)

    _, original_next = runtime.step(
        torch.tensor([[0.7, 0.0]]), torch.zeros((1, 2)), state, step_index=1
    )
    _, restored_next = runtime.step(
        torch.tensor([[0.7, 0.0]]), torch.zeros((1, 2)), restored, step_index=1
    )
    assert torch.equal(original_next.active_mask, restored_next.active_mask)


def test_requires_consecutive_steps_and_matching_shapes():
    runtime = PredictiveSparseRuntime()
    state = runtime.initial_state(1, 2)
    values = torch.zeros((1, 2))

    with pytest.raises(PredictiveSparseRuntimeError, match="consecutive"):
        runtime.step(values, values, state, step_index=1)

    with pytest.raises(ValueError, match="predicted must match"):
        runtime.step(values, torch.zeros((1, 3)), state, step_index=0)


def test_uncertainty_and_salience_must_be_valid():
    runtime = PredictiveSparseRuntime()
    state = runtime.initial_state(1, 2)
    values = torch.zeros((1, 2))

    with pytest.raises(ValueError, match="uncertainty must be finite"):
        runtime.step(
            values, values, state, step_index=0,
            uncertainty=torch.tensor([[float("nan"), 1.0]]),
        )

    with pytest.raises(ValueError, match="salience must be finite"):
        runtime.step(
            values, values, state, step_index=0,
            salience=torch.tensor([[1.0, float("inf")]]),
        )


def test_mandatory_mask_requires_boolean_dtype():
    runtime = PredictiveSparseRuntime()
    state = runtime.initial_state(1, 2)
    values = torch.zeros((1, 2))

    with pytest.raises(TypeError, match="torch.bool"):
        runtime.step(
            values, values, state, step_index=0,
            mandatory_mask=torch.tensor([[0, 1]]),
        )
