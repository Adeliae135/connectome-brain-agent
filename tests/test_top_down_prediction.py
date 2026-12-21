import pytest
import torch

from perception.contracts import SensorModality
from perception.sensory_cortex import EncodedSensorySignal
from perception.top_down_prediction import (
    TopDownSensoryPrediction,
    TopDownSensoryPredictionComparator,
)


def prediction(*, vector=None, confidence=1.0, target=20, generated=10, version="v1"):
    return TopDownSensoryPrediction(
        modality=SensorModality.SCREEN,
        target_timestamp_ns=target,
        generated_timestamp_ns=generated,
        source_region="association_cortex",
        encoder_id="vision-encoder",
        encoder_version=version,
        expected_representation=torch.tensor([1.0, 0.0]) if vector is None else vector,
        confidence=confidence,
    )


def actual(*, vector=None, timestamp=20, version="v1"):
    return EncodedSensorySignal(
        modality=SensorModality.SCREEN,
        source="display-0",
        sequence=1,
        timestamp_ns=timestamp,
        encoder_id="vision-encoder",
        encoder_version=version,
        representation=torch.tensor([1.0, 0.0]) if vector is None else vector,
    )


def test_matching_prediction_produces_zero_error():
    result = TopDownSensoryPredictionComparator.compare(prediction(), actual())
    assert result.cosine_error == pytest.approx(0.0)
    assert result.precision_weighted_error == pytest.approx(0.0)


def test_opposite_prediction_produces_maximum_error_and_confidence_weighting():
    result = TopDownSensoryPredictionComparator.compare(
        prediction(confidence=0.25),
        actual(vector=torch.tensor([-1.0, 0.0])),
    )
    assert result.cosine_error == pytest.approx(1.0)
    assert result.precision_weighted_error == pytest.approx(0.25)


def test_prediction_must_match_encoder_version_and_target_timestamp():
    with pytest.raises(ValueError, match="provenance"):
        TopDownSensoryPredictionComparator.compare(prediction(), actual(version="v2"))
    with pytest.raises(ValueError, match="timestamp"):
        TopDownSensoryPredictionComparator.compare(prediction(), actual(timestamp=21))


def test_prediction_cannot_be_generated_after_target():
    with pytest.raises(ValueError, match="after"):
        prediction(generated=21, target=20)


def test_prediction_vectors_must_be_finite_and_nonzero():
    with pytest.raises(ValueError, match="finite"):
        prediction(vector=torch.tensor([float("nan"), 0.0]))
    with pytest.raises(ValueError, match="zero"):
        prediction(vector=torch.zeros(2))


def test_modality_mismatch_is_rejected():
    item = actual()
    changed = EncodedSensorySignal(
        modality=SensorModality.MICROPHONE,
        source=item.source,
        sequence=item.sequence,
        timestamp_ns=item.timestamp_ns,
        encoder_id=item.encoder_id,
        encoder_version=item.encoder_version,
        representation=item.representation,
    )
    with pytest.raises(ValueError, match="modality"):
        TopDownSensoryPredictionComparator.compare(prediction(), changed)


from perception.top_down_prediction import TopDownPredictionBuffer


def test_prediction_buffer_matches_exact_target_and_consumes_once():
    buffer = TopDownPredictionBuffer()
    buffer.publish(prediction(target=20))
    result = buffer.compare(actual(timestamp=20))
    assert result is not None
    assert result.cosine_error == pytest.approx(0.0)
    assert buffer.pending_count() == 0
    assert buffer.compare(actual(timestamp=20)) is None


def test_prediction_buffer_waits_for_future_target():
    buffer = TopDownPredictionBuffer()
    buffer.publish(prediction(target=30))
    assert buffer.compare(actual(timestamp=20)) is None
    assert buffer.pending_count() == 1
    assert buffer.compare(actual(timestamp=30)) is not None


def test_prediction_buffer_discards_late_predictions():
    buffer = TopDownPredictionBuffer()
    buffer.publish(prediction(target=20))
    assert buffer.compare(actual(timestamp=21)) is None
    assert buffer.discarded_stale == 1


def test_prediction_buffer_is_bounded_and_counts_overflow():
    buffer = TopDownPredictionBuffer(max_pending_per_modality=2)
    buffer.publish(prediction(target=20))
    buffer.publish(prediction(target=30, generated=11))
    buffer.publish(prediction(target=40, generated=12))
    assert buffer.pending_count() == 2
    assert buffer.discarded_overflow == 1


def test_prediction_buffer_requires_ordered_publication():
    buffer = TopDownPredictionBuffer()
    buffer.publish(prediction(target=30))
    with pytest.raises(ValueError, match="nondecreasing"):
        buffer.publish(prediction(target=20, generated=11))


def test_prediction_buffer_rejects_duplicate_target_timestamp():
    buffer = TopDownPredictionBuffer()
    buffer.publish(prediction(target=20))
    with pytest.raises(ValueError, match="one pending prediction"):
        buffer.publish(prediction(target=20, generated=11))



def test_source_sequence_addressing_matches_with_timestamp_jitter():
    item = TopDownSensoryPrediction(
        modality=SensorModality.SCREEN,
        target_timestamp_ns=15,
        generated_timestamp_ns=10,
        source_region="association_cortex",
        encoder_id="vision-encoder",
        encoder_version="v1",
        expected_representation=torch.tensor([1.0, 0.0]),
        target_source="display-0",
        target_sequence=42,
    )
    observed = EncodedSensorySignal(
        modality=SensorModality.SCREEN,
        source="display-0",
        sequence=42,
        timestamp_ns=25,
        encoder_id="vision-encoder",
        encoder_version="v1",
        representation=torch.tensor([1.0, 0.0]),
    )

    result = TopDownSensoryPredictionComparator.compare(item, observed)

    assert result.timestamp_ns == 25
    assert result.cosine_error == pytest.approx(0.0)


def test_prediction_buffer_matches_source_sequence_not_other_source():
    buffer = TopDownPredictionBuffer()
    first = prediction(target=15, generated=10)
    first = TopDownSensoryPrediction(
        **{
            **first.__dict__,
            "target_source": "display-A",
            "target_sequence": 3,
        }
    )
    second = TopDownSensoryPrediction(
        modality=SensorModality.SCREEN,
        target_timestamp_ns=15,
        generated_timestamp_ns=10,
        source_region="association_cortex",
        encoder_id="vision-encoder",
        encoder_version="v1",
        expected_representation=torch.tensor([1.0, 0.0]),
        target_source="display-B",
        target_sequence=3,
    )
    buffer.publish(first)
    buffer.publish(second)
    observed = EncodedSensorySignal(
        modality=SensorModality.SCREEN,
        source="display-B",
        sequence=3,
        timestamp_ns=22,
        encoder_id="vision-encoder",
        encoder_version="v1",
        representation=torch.tensor([1.0, 0.0]),
    )

    result = buffer.compare(observed)

    assert result is not None
    assert buffer.pending_count() == 1
