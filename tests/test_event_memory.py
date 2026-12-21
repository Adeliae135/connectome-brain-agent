import pytest
import torch

from memory.event_memory import EventMemoryStore
from memory.long_term_memory import LongTermMemory
from memory.multimodal_sensory_archive import MultimodalSensoryArchive
from perception.event_segmentation import SegmentedEvent


def make_event(start, end, value=1.0, *, visual=2, audio=2, error=0.2, score=0.7):
    return SegmentedEvent(
        start_timestamp_ns=start,
        end_timestamp_ns=end,
        observation_count=4,
        embedding=torch.tensor([value, 0.5], dtype=torch.float32),
        visual_observation_count=visual,
        audio_observation_count=audio,
        mean_prediction_error=error,
        max_boundary_score=score,
    )


def test_event_embedding_and_metadata_survive_store_restart(tmp_path):
    store = EventMemoryStore(LongTermMemory(tmp_path / "memory"))
    saved = store.store_event(
        make_event(100, 200), episode_id="episode-a",
        source_sensory_event_ids=("sensory-1", "sensory-2"),
        event_id="event-a",
    )
    restored = EventMemoryStore(LongTermMemory(tmp_path / "memory")).get_event("event-a")
    assert restored is not None
    assert restored.memory_id == saved.memory_id
    assert torch.equal(restored.embedding, saved.embedding)
    assert restored.duration_ns == 100
    assert restored.source_sensory_event_ids == ("sensory-1", "sensory-2")
    assert restored.visual_observation_count == 2
    assert restored.audio_observation_count == 2


def test_temporal_predecessor_and_successor_are_persisted(tmp_path):
    store = EventMemoryStore(LongTermMemory(tmp_path))
    first = store.store_event(make_event(0, 10), episode_id="ep", event_id="first")
    second = store.store_event(
        make_event(11, 20, value=2.0), episode_id="ep",
        previous_event_id=first.event_id, event_id="second",
    )
    assert store.get_previous_event(second.event_id).event_id == first.event_id
    assert [item.event_id for item in store.get_next_events(first.event_id)] == ["second"]
    assert second.previous_event_id == "first"


def test_event_queries_filter_episode_time_and_source(tmp_path):
    store = EventMemoryStore(LongTermMemory(tmp_path))
    store.store_event(
        make_event(0, 10), episode_id="ep-a",
        source_sensory_event_ids=("source-a",), event_id="a",
    )
    store.store_event(
        make_event(20, 30), episode_id="ep-a",
        source_sensory_event_ids=("source-b",), previous_event_id="a", event_id="b",
    )
    store.store_event(make_event(5, 15), episode_id="ep-b", event_id="c")
    assert [item.event_id for item in store.iter_events(episode_id="ep-a")] == ["a", "b"]
    assert [item.event_id for item in store.iter_events(start_ns=25, end_ns=40)] == ["b"]
    assert [item.event_id for item in store.iter_events(source_sensory_event_id="source-a")] == ["a"]


def test_source_archive_references_are_validated_when_archive_is_configured(tmp_path):
    archive = MultimodalSensoryArchive(tmp_path / "archive")
    source = archive.store_event(
        b"frame", episode_id="ep", modality="vision", timestamp_ns=5,
    )
    store = EventMemoryStore(LongTermMemory(tmp_path / "memory"), sensory_archive=archive)
    saved = store.store_event(
        make_event(0, 10), episode_id="ep",
        source_sensory_event_ids=(source.event_id,),
    )
    assert saved.source_sensory_event_ids == (source.event_id,)
    with pytest.raises(KeyError, match="unknown sensory"):
        store.store_event(
            make_event(20, 30), episode_id="ep",
            source_sensory_event_ids=("missing",),
        )
    with pytest.raises(ValueError, match="different episode"):
        store.store_event(
            make_event(20, 30), episode_id="other",
            source_sensory_event_ids=(source.event_id,),
        )


def test_invalid_predecessor_and_overlapping_sequence_are_rejected(tmp_path):
    store = EventMemoryStore(LongTermMemory(tmp_path))
    store.store_event(make_event(10, 20), episode_id="ep", event_id="first")
    with pytest.raises(KeyError, match="previous event"):
        store.store_event(
            make_event(21, 30), episode_id="ep", previous_event_id="missing",
        )
    with pytest.raises(ValueError, match="end after"):
        store.store_event(
            make_event(15, 25), episode_id="ep", previous_event_id="first",
        )
    with pytest.raises(ValueError, match="different episode"):
        store.store_event(
            make_event(21, 30), episode_id="other", previous_event_id="first",
        )


def test_duplicate_event_id_is_rejected_without_overwriting(tmp_path):
    store = EventMemoryStore(LongTermMemory(tmp_path))
    store.store_event(make_event(0, 10), episode_id="ep", event_id="same")
    with pytest.raises(ValueError, match="already exists"):
        store.store_event(make_event(11, 20), episode_id="ep", event_id="same")
    assert len(tuple(store.iter_events())) == 1


def test_invalid_event_embedding_and_metrics_are_rejected(tmp_path):
    store = EventMemoryStore(LongTermMemory(tmp_path))
    bad = make_event(0, 10)
    object.__setattr__(bad, "embedding", torch.tensor([float("nan")]))
    with pytest.raises(ValueError, match="finite"):
        store.store_event(bad, episode_id="ep")
    with pytest.raises(ValueError, match="ordered"):
        store.store_event(make_event(10, 5), episode_id="ep")


def test_temporal_order_is_not_labeled_semantic_or_causal(tmp_path):
    store = EventMemoryStore(LongTermMemory(tmp_path))
    first = store.store_event(make_event(0, 10), episode_id="ep", event_id="a")
    second = store.store_event(
        make_event(11, 20), episode_id="ep", previous_event_id="a", event_id="b",
    )
    metadata = store.memory.get_record(second.memory_id).metadata
    assert metadata["temporal_relation"] == "follows"
    assert "causal" not in metadata
    assert "semantic" not in metadata
    assert first.previous_event_id is None
