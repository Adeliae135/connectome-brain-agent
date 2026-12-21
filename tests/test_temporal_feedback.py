import pytest
import torch
from torch import nn

from perception.sensory_cortex import EncodedSensorySignal
from perception.temporal_feedback import OnlineTemporalPredictionFeedback
from perception.contracts import SensorModality


class ConstantPredictor(nn.Module):
    def __init__(self, embedding_dim=2, value=0.0):
        super().__init__()
        self.embedding_dim = embedding_dim
        self.horizon = 2
        self.value = nn.Parameter(torch.full((embedding_dim,), value))

    def forward(self, contexts):
        return self.value.view(1, 1, -1).expand(contexts.shape[0], self.horizon, -1)


def signal(sequence, *, version="1", vector=None):
    return EncodedSensorySignal(
        modality=SensorModality.SCREEN,
        source="screen-0",
        sequence=sequence,
        timestamp_ns=sequence + 1,
        encoder_id="vision",
        encoder_version=version,
        representation=torch.tensor([1.0, 0.0]) if vector is None else vector,
    )


def test_feedback_waits_for_full_context_then_emits_bounded_error():
    feedback = OnlineTemporalPredictionFeedback(
        {SensorModality.SCREEN: ConstantPredictor()},
        context_length=2,
        error_scale=1.0,
    )
    assert feedback.observe(signal(0)).ready is False
    assert feedback.observe(signal(1)).ready is False
    result = feedback.observe(signal(2))
    assert result.ready is True
    assert result.raw_mse == pytest.approx(0.5)
    assert result.normalized_error == pytest.approx(1.0 - torch.exp(torch.tensor(-0.5)).item())


def test_encoder_version_change_resets_context():
    feedback = OnlineTemporalPredictionFeedback(
        {SensorModality.SCREEN: ConstantPredictor()},
        context_length=1,
        error_scale=1.0,
    )
    feedback.observe(signal(0))
    result = feedback.observe(signal(1, version="2"))
    assert result.ready is False


def test_non_monotonic_timestamps_are_rejected():
    feedback = OnlineTemporalPredictionFeedback(
        {SensorModality.SCREEN: ConstantPredictor()},
        context_length=1,
        error_scale=1.0,
    )
    feedback.observe(signal(2))
    with pytest.raises(ValueError, match="strictly increasing"):
        feedback.observe(signal(1))


def test_nonfinite_embedding_is_rejected():
    feedback = OnlineTemporalPredictionFeedback(
        {SensorModality.SCREEN: ConstantPredictor()},
        context_length=1,
        error_scale=1.0,
    )
    with pytest.raises(ValueError, match="non-finite"):
        feedback.observe(signal(0, vector=torch.tensor([float("nan"), 0.0])))


def test_error_scale_must_be_positive():
    with pytest.raises(ValueError, match="positive"):
        OnlineTemporalPredictionFeedback(
            {SensorModality.SCREEN: ConstantPredictor()},
            context_length=1,
            error_scale=0.0,
        )
