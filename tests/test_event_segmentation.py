import pytest
import torch

from perception.event_segmentation import MultimodalEventSegmenter


def _vec(x, y=0.0):
    return torch.tensor([x, y], dtype=torch.float32)


def test_stream_flush_creates_summary_and_tracks_modalities():
    segmenter = MultimodalEventSegmenter(boundary_threshold=0.9)
    assert segmenter.add(10, visual_embedding=_vec(1), audio_embedding=_vec(1)) is None
    assert segmenter.add(20, visual_embedding=_vec(1)) is None
    event = segmenter.flush()
    assert event is not None
    assert event.start_timestamp_ns == 10
    assert event.end_timestamp_ns == 20
    assert event.observation_count == 2
    assert event.visual_observation_count == 2
    assert event.audio_observation_count == 1
    assert event.embedding.shape == (2,)


def test_boundary_requires_consecutive_novel_observations():
    segmenter = MultimodalEventSegmenter(
        boundary_threshold=0.25, boundary_patience=2,
        min_event_observations=2, novelty_weight=1.0,
    )
    segmenter.add(0, visual_embedding=_vec(1))
    segmenter.add(1, visual_embedding=_vec(1))
    assert segmenter.add(2, visual_embedding=_vec(0, 1)) is None
    completed = segmenter.add(3, visual_embedding=_vec(0, 1))
    assert completed is not None
    assert completed.start_timestamp_ns == 0
    assert completed.end_timestamp_ns == 1
    next_event = segmenter.flush()
    assert next_event is not None
    assert next_event.start_timestamp_ns == 2
    assert next_event.end_timestamp_ns == 3


def test_single_spike_is_merged_back_into_current_event():
    segmenter = MultimodalEventSegmenter(
        boundary_threshold=0.25, boundary_patience=2,
        min_event_observations=2, novelty_weight=1.0,
    )
    segmenter.add(0, visual_embedding=_vec(1))
    segmenter.add(1, visual_embedding=_vec(1))
    segmenter.add(2, visual_embedding=_vec(0, 1))
    segmenter.add(3, visual_embedding=_vec(1))
    event = segmenter.flush()
    assert event is not None
    assert event.observation_count == 4


def test_prediction_error_contributes_to_boundary_score():
    segmenter = MultimodalEventSegmenter(
        boundary_threshold=0.5, boundary_patience=1,
        min_event_observations=1, novelty_weight=0.0,
    )
    segmenter.add(0, visual_embedding=_vec(1))
    completed = segmenter.add(1, visual_embedding=_vec(1), prediction_error=0.9)
    assert completed is not None
    assert completed.observation_count == 1


def test_missing_modality_is_not_fabricated():
    segmenter = MultimodalEventSegmenter(boundary_threshold=1.0)
    segmenter.add(0, visual_embedding=_vec(1))
    segmenter.add(1, audio_embedding=_vec(1))
    event = segmenter.flush()
    assert event is not None
    assert event.visual_observation_count == 1
    assert event.audio_observation_count == 1


@pytest.mark.parametrize("bad", [torch.zeros(2), torch.tensor([float("nan"), 1.0]), torch.ones(2, 2)])
def test_invalid_embeddings_are_rejected(bad):
    segmenter = MultimodalEventSegmenter()
    with pytest.raises((TypeError, ValueError)):
        segmenter.add(0, visual_embedding=bad)


def test_rejects_dimension_changes_and_non_monotonic_time():
    segmenter = MultimodalEventSegmenter()
    segmenter.add(10, visual_embedding=_vec(1))
    with pytest.raises(ValueError, match="dimension"):
        segmenter.add(11, visual_embedding=torch.ones(3))
    with pytest.raises(ValueError, match="monotonically"):
        segmenter.add(9, visual_embedding=_vec(1))


def test_prediction_error_range_is_validated():
    segmenter = MultimodalEventSegmenter()
    with pytest.raises(ValueError, match=r"\[0, 1\]"):
        segmenter.add(0, visual_embedding=_vec(1), prediction_error=1.5)


def test_reset_discards_unfinalized_event():
    segmenter = MultimodalEventSegmenter()
    segmenter.add(0, visual_embedding=_vec(1))
    segmenter.reset()
    assert segmenter.flush() is None
