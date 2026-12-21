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
