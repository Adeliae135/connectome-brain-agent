import pytest
import torch

from core.brain_model import HemisphericDualCortex
from perception.contracts import SensorModality
from perception.hemispheric_prediction_bridge import HemisphericPredictionPublisher
from perception.sensory_cortex import EncoderDescriptor, SensoryCortex
from perception.top_down_prediction import TopDownPredictionBuffer, TopDownSensoryPredictor


class ScreenEncoder:
    def __init__(self):
        self.descriptor = EncoderDescriptor(
            modality=SensorModality.SCREEN,
            encoder_id="screen-latent",
            version="v1",
            output_dim=6,
        )

    def encode(self, packet):
        raise NotImplementedError


def make_cortex():
    return HemisphericDualCortex(
        hidden_dim=8,
        num_experts=4,
        hcp_adj=torch.eye(4),
        h01_mask=torch.eye(8),
    )


def test_dual_cortex_exposes_concatenated_left_right_activity_context():
    model = make_cortex()
    output, context = model(
        torch.randn(2, 8),
        surprise=0.0,
        focus_gain=torch.ones(2, 1),
        return_hemispheric_context=True,
    )
    assert output.shape == (2, 8)
    assert context.shape == (2, 16)
    assert torch.isfinite(context).all()


def test_dual_cortex_can_return_state_and_hemispheric_context_together():
    model = make_cortex()
    output, state, context = model(
        torch.randn(1, 8),
        surprise=0.0,
        focus_gain=torch.ones(1, 1),
        update_state=True,
        return_state=True,
        return_hemispheric_context=True,
    )
    assert output.shape == (1, 8)
    assert context.shape == (1, 16)
    assert state.astrocyte.context.shape == (1, 8)


def test_publisher_generates_encoder_versioned_prediction_from_cortical_context():
    model = make_cortex()
    _, context = model(
        torch.randn(1, 8),
        surprise=0.0,
        focus_gain=torch.ones(1, 1),
        return_hemispheric_context=True,
    )
    sensory_cortex = SensoryCortex()
    sensory_cortex.register_encoder(ScreenEncoder())
    buffer = TopDownPredictionBuffer()
    publisher = HemisphericPredictionPublisher(
        {SensorModality.SCREEN: TopDownSensoryPredictor(context_dim=16, embedding_dim=6)},
        buffer,
    )
    messages = publisher.publish(
        context[0],
        sensory_cortex,
        target_timestamp_ns=200,
        generated_timestamp_ns=100,
    )
    assert len(messages) == 1
    assert messages[0].encoder_id == "screen-latent"
    assert messages[0].encoder_version == "v1"
    assert messages[0].expected_representation.shape == (6,)
    assert buffer.pending_count(SensorModality.SCREEN) == 1


def test_publisher_rejects_context_dimension_or_encoder_output_mismatch():
    sensory_cortex = SensoryCortex()
    sensory_cortex.register_encoder(ScreenEncoder())
    publisher = HemisphericPredictionPublisher(
        {SensorModality.SCREEN: TopDownSensoryPredictor(context_dim=15, embedding_dim=6)},
        TopDownPredictionBuffer(),
    )
    with pytest.raises(ValueError, match="context_dim"):
        publisher.publish(
            torch.randn(16), sensory_cortex,
            target_timestamp_ns=20, generated_timestamp_ns=10,
        )
    wrong_output = HemisphericPredictionPublisher(
        {SensorModality.SCREEN: TopDownSensoryPredictor(context_dim=16, embedding_dim=5)},
        TopDownPredictionBuffer(),
    )
    with pytest.raises(ValueError, match="output_dim"):
        wrong_output.publish(
            torch.randn(16), sensory_cortex,
            target_timestamp_ns=20, generated_timestamp_ns=10,
        )


def test_publisher_rejects_missing_encoder_and_unknown_modality():
    publisher = HemisphericPredictionPublisher(
        {SensorModality.SCREEN: TopDownSensoryPredictor(context_dim=16, embedding_dim=6)},
        TopDownPredictionBuffer(),
    )
    with pytest.raises(ValueError, match="no sensory encoder"):
        publisher.publish(
            torch.randn(16), SensoryCortex(),
            target_timestamp_ns=20, generated_timestamp_ns=10,
        )
    with pytest.raises(ValueError, match="no top-down predictor"):
        publisher.publish(
            torch.randn(16), SensoryCortex(),
            target_timestamp_ns=20, generated_timestamp_ns=10,
            modalities=[SensorModality.MICROPHONE],
        )


def test_publisher_rejects_batched_context_and_invalid_timestamps():
    publisher = HemisphericPredictionPublisher(
        {SensorModality.SCREEN: TopDownSensoryPredictor(context_dim=16, embedding_dim=6)},
        TopDownPredictionBuffer(),
    )
    with pytest.raises(TypeError, match="rank-1"):
        publisher.publish(
            torch.randn(2, 16), SensoryCortex(),
            target_timestamp_ns=20, generated_timestamp_ns=10,
        )
    with pytest.raises(ValueError, match="non-negative integer"):
        publisher.publish(
            torch.randn(16), SensoryCortex(),
            target_timestamp_ns=-1, generated_timestamp_ns=10,
        )
