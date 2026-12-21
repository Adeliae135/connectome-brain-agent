import sqlite3

import pytest

from memory.multimodal_sensory_archive import MultimodalSensoryArchive


def test_archive_preserves_original_vision_and_audio_payloads(tmp_path):
    archive = MultimodalSensoryArchive(tmp_path)
    vision = archive.store_event(
        b"image-bytes", episode_id="episode-1", modality="vision",
        timestamp_ns=1_000_000, media_type="image/jpeg",
        metadata={"frame_index": 12, "camera": "front"},
    )
    audio = archive.store_event(
        b"audio-bytes", episode_id="episode-1", modality="audio",
        timestamp_ns=1_100_000, duration_ns=500_000,
        media_type="audio/wav", metadata={"sample_rate": 16000},
    )

    assert archive.load_payload(vision.event_id) == b"image-bytes"
    assert archive.load_payload(audio.event_id) == b"audio-bytes"
    assert vision.episode_id == audio.episode_id
    assert vision.metadata["frame_index"] == 12
    assert audio.duration_ns == 500_000


def test_event_queries_are_time_ordered_and_paginated(tmp_path):
    archive = MultimodalSensoryArchive(tmp_path)
    ids = [
        archive.store_event(
            f"payload-{index}".encode(), episode_id="ep",
            modality="vision" if index % 2 == 0 else "audio",
            timestamp_ns=index * 10,
        ).event_id
        for index in range(5)
    ]

    first = tuple(archive.iter_events(episode_id="ep", limit=2))
    second = tuple(archive.iter_events(episode_id="ep", limit=2, offset=2))
    audio = tuple(archive.iter_events(modality="audio", limit=10))

    assert [item.event_id for item in first] == ids[:2]
    assert [item.event_id for item in second] == ids[2:4]
    assert all(item.modality == "audio" for item in audio)


def test_cross_modal_associations_are_persistent_and_typed(tmp_path):
    archive = MultimodalSensoryArchive(tmp_path)
    vision = archive.store_event(
        b"frame", episode_id="ep", modality="vision", timestamp_ns=10,
    )
    audio = archive.store_event(
        b"sound", episode_id="ep", modality="audio", timestamp_ns=11,
    )
    association = archive.associate_events(
        vision.event_id, audio.event_id, relation="same_observed_event",
        metadata={"alignment_delta_ns": 1},
    )

    restored = tuple(archive.iter_associations(vision.event_id))
    assert association.relation == "same_observed_event"
    assert len(restored) == 1
    assert restored[0].target_event_id == audio.event_id
    assert restored[0].metadata["alignment_delta_ns"] == 1


def test_payload_integrity_is_checked_on_read(tmp_path):
    archive = MultimodalSensoryArchive(tmp_path)
    event = archive.store_event(
        b"original", episode_id="ep", modality="audio", timestamp_ns=0,
    )
    (archive.payload_dir / f"{event.event_id}.blob").write_bytes(b"corrupted")

    with pytest.raises(IOError, match="integrity"):
        archive.load_payload(event.event_id)


def test_explicit_event_deletion_removes_payload_and_associations(tmp_path):
    archive = MultimodalSensoryArchive(tmp_path)
    first = archive.store_event(
        b"first", episode_id="ep", modality="vision", timestamp_ns=0,
    )
    second = archive.store_event(
        b"second", episode_id="ep", modality="audio", timestamp_ns=1,
    )
    archive.associate_events(first.event_id, second.event_id)

    assert archive.delete_event(first.event_id)
    assert not (archive.payload_dir / f"{first.event_id}.blob").exists()
    assert tuple(archive.iter_associations(second.event_id)) == ()
    assert not archive.delete_event(first.event_id)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"episode_id": "", "modality": "vision", "timestamp_ns": 0},
        {"episode_id": "ep", "modality": "lidar", "timestamp_ns": 0},
        {"episode_id": "ep", "modality": "audio", "timestamp_ns": -1},
        {"episode_id": "ep", "modality": "audio", "timestamp_ns": True},
    ],
)
def test_invalid_event_metadata_is_rejected(tmp_path, kwargs):
    archive = MultimodalSensoryArchive(tmp_path)
    with pytest.raises((TypeError, ValueError)):
        archive.store_event(b"payload", **kwargs)


def test_non_json_metadata_is_rejected(tmp_path):
    archive = MultimodalSensoryArchive(tmp_path)
    with pytest.raises(ValueError, match="JSON-compatible"):
        archive.store_event(
            b"payload", episode_id="ep", modality="vision",
            timestamp_ns=0, metadata={"bad": object()},
        )


def test_association_requires_existing_distinct_events(tmp_path):
    archive = MultimodalSensoryArchive(tmp_path)
    event = archive.store_event(
        b"payload", episode_id="ep", modality="vision", timestamp_ns=0,
    )
    with pytest.raises(ValueError, match="itself"):
        archive.associate_events(event.event_id, event.event_id)
    with pytest.raises(sqlite3.IntegrityError):
        archive.associate_events(event.event_id, "missing")


def test_event_id_cannot_escape_payload_directory(tmp_path):
    archive = MultimodalSensoryArchive(tmp_path)
    with pytest.raises(ValueError, match="event_id"):
        archive.store_event(
            b"payload", episode_id="ep", modality="vision",
            timestamp_ns=0, event_id="../outside",
        )
