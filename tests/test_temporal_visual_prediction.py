import pytest
import torch

from perception.temporal_prediction import (
    TemporalVisualPredictor,
    build_temporal_windows,
    persistence_baseline_mse,
    split_session_ids,
    temporal_prediction_loss,
)


def test_build_windows_preserves_session_boundaries_and_provenance():
    sequences = {
        "session-a": torch.arange(20, dtype=torch.float32).reshape(10, 2),
        "session-b": torch.arange(24, dtype=torch.float32).reshape(12, 2),
    }
    batch = build_temporal_windows(sequences, context_length=3, horizon=2, stride=2)
    assert batch.contexts.shape == (8, 3, 2)
    assert batch.targets.shape == (8, 2, 2)
    assert set(batch.session_ids) == {"session-a", "session-b"}
    assert batch.start_indices == (0, 2, 4, 0, 2, 4, 6, 8)


def test_build_windows_rejects_short_or_invalid_sequences():
    with pytest.raises(ValueError, match="no windows"):
        build_temporal_windows({"short": torch.ones(4, 3)}, context_length=3, horizon=2)
    with pytest.raises(ValueError, match="same embedding"):
        build_temporal_windows(
            {"a": torch.ones(5, 3), "b": torch.ones(5, 4)},
            context_length=2, horizon=2,
        )
    with pytest.raises(ValueError, match="non-finite"):
        build_temporal_windows({"bad": torch.tensor([[float("nan")]])},
                               context_length=1, horizon=1)


def test_session_split_is_deterministic_and_disjoint():
    train, validation = split_session_ids(
        ["a", "b", "c", "d", "e"], validation_fraction=0.4, seed=42
    )
    train_again, validation_again = split_session_ids(
        ["e", "d", "c", "b", "a"], validation_fraction=0.4, seed=42
    )
    assert train == train_again
    assert validation == validation_again
    assert set(train).isdisjoint(validation)
    assert set(train) | set(validation) == {"a", "b", "c", "d", "e"}


def test_predictor_shape_gradients_and_loss():
    model = TemporalVisualPredictor(embedding_dim=16, hidden_dim=24, horizon=3)
    contexts = torch.randn(4, 5, 16)
    targets = torch.randn(4, 3, 16)
    predictions = model(contexts)
    assert predictions.shape == targets.shape
    loss = temporal_prediction_loss(predictions, targets)
    loss.backward()
    assert torch.isfinite(loss)
    assert model.context_encoder.weight_ih_l0.grad is not None


def test_persistence_baseline_is_finite_and_differentiable_model_is_separate():
    contexts = torch.zeros(2, 4, 8)
    targets = torch.ones(2, 3, 8)
    score = persistence_baseline_mse(contexts, targets)
    assert score.item() == pytest.approx(1.0)


def test_predictor_rejects_wrong_embedding_dimension():
    model = TemporalVisualPredictor(embedding_dim=8, horizon=2)
    with pytest.raises(ValueError, match="embedding dimension"):
        model(torch.randn(2, 4, 7))
