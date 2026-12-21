import pytest
import torch

from perception.contracts import SensorModality
from perception.top_down_prediction import TopDownSensoryPredictor, top_down_prediction_loss


def test_predictor_maps_cortical_state_to_normalized_sensory_embedding():
    model = TopDownSensoryPredictor(context_dim=12, embedding_dim=8, hidden_dim=16)
    prediction, log_variance = model(torch.randn(4, 12))
    assert prediction.shape == (4, 8)
    assert log_variance.shape == (4,)
    assert torch.allclose(
        torch.linalg.vector_norm(prediction, dim=-1),
        torch.ones(4),
        atol=1e-5,
    )


def test_predictor_emits_versioned_top_down_message():
    model = TopDownSensoryPredictor(context_dim=6, embedding_dim=4)
    message = model.predict(
        torch.randn(6),
        modality=SensorModality.SCREEN,
        target_timestamp_ns=200,
        generated_timestamp_ns=100,
        source_region="association_cortex",
        encoder_id="vision-latent",
        encoder_version="v3",
        prediction_id="pred-200",
    )
    assert message.modality is SensorModality.SCREEN
    assert message.target_timestamp_ns == 200
    assert message.generated_timestamp_ns == 100
    assert message.encoder_id == "vision-latent"
    assert message.encoder_version == "v3"
    assert message.prediction_id == "pred-200"
    assert message.expected_representation.shape == (4,)
    assert 0.0 < message.confidence < 1.0


def test_predictor_rejects_wrong_context_shape():
    model = TopDownSensoryPredictor(context_dim=6, embedding_dim=4)
    with pytest.raises(ValueError, match="feature dimension"):
        model(torch.randn(2, 5))


def test_prediction_loss_backpropagates_to_prediction_and_precision_heads():
    model = TopDownSensoryPredictor(context_dim=6, embedding_dim=4)
    context = torch.randn(5, 6)
    target = torch.nn.functional.normalize(torch.randn(5, 4), dim=-1)
    prediction, log_variance = model(context)
    loss = top_down_prediction_loss(prediction, log_variance, target)
    loss.backward()
    assert torch.isfinite(loss)
    assert model.embedding_head.weight.grad is not None
    assert model.log_variance_head.weight.grad is not None


def test_prediction_loss_rejects_zero_target_embedding():
    with pytest.raises(ValueError, match="non-zero"):
        top_down_prediction_loss(
            torch.randn(2, 4),
            torch.zeros(2),
            torch.zeros(2, 4),
        )
