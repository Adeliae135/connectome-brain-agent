import pytest

from memory.multimodal_sensory_archive import MultimodalSensoryArchive
from perception.contracts import SensorModality
from perception.sensory_cortex import (
    EncodedSensorySignal,
    EncoderDescriptor,
    SensoryCortex,
)
from perception.sensory_archive_replay import SensoryArchiveReplayAdapter


class _VectorEncoder:
    def __init__(self, modality=SensorModality.SCREEN):
        self.descriptor = EncoderDescriptor(
            modality=modality,
            encoder_id="replay-test",
            version="1",
            output_dim=2,
        )

    def encode(self, packet):
        return EncodedSensorySignal(
            modality=packet.modality,
            source=packet.source,
            sequence=packet.sequence,
            timestamp_ns=packet.timestamp_ns,
            encoder_id=self.descriptor.encoder_id,
            encoder_version=self.descriptor.version,
            representation=packet.payload,
        )


def _store(archive, *, sequence=4, timestamp=1234, source="display-0",
           modality="vision", metadata=None, payload=b"encoded-test-payload"):
    event_metadata = {
        "sensor_modality": "screen",
        "source": source,
        "sequence": sequence,
        "status": "valid",
        "channel_order": "RGB",
    }
    event_metadata.update(metadata or {})
    return archive.store_event(
        payload,
        episode_id="episode-1",
        modality=modality,
        timestamp_ns=timestamp,
        media_type="application/octet-stream",
        metadata=event_metadata,
    )


def _adapter(archive):
    cortex = SensoryCortex()
    cortex.register_encoder(_VectorEncoder())
    return SensoryArchiveReplayAdapter(
        archive,
        cortex,
        payload_decoders={
            SensorModality.SCREEN: lambda raw, metadata: [len(raw), metadata["sequence"]]
        },
    )


def test_replay_restores_packet_provenance_and_maps_signal_to_archive_event(tmp_path):
    archive = MultimodalSensoryArchive(tmp_path)
    record = _store(archive)
    result = _adapter(archive).replay(episode_id="episode-1")

    assert result.event_ids == (record.event_id,)
    assert len(result.events) == 1
    replayed = result.events[0]
    assert replayed.packet.modality is SensorModality.SCREEN
    assert replayed.packet.source == "display-0"
    assert replayed.packet.sequence == 4
    assert replayed.packet.timestamp_ns == 1234
    assert replayed.packet.payload == [len(b"encoded-test-payload"), 4]
    assert replayed.signal is not None
    assert replayed.signal.source == replayed.packet.source
    assert replayed.signal.sequence == replayed.packet.sequence
    assert result.signals == (replayed.signal,)


def test_replay_is_bounded_and_uses_archive_pagination(tmp_path):
    archive = MultimodalSensoryArchive(tmp_path)
    first = _store(archive, sequence=1, timestamp=10)
    second = _store(archive, sequence=2, timestamp=20)
    third = _store(archive, sequence=3, timestamp=30)

    result = _adapter(archive).replay(episode_id="episode-1", limit=1, offset=1)

    assert result.event_ids == (second.event_id,)
    assert result.event_ids != (first.event_id, third.event_id)


def test_replay_filters_exact_original_modality_within_archive_modality_group(tmp_path):
    archive = MultimodalSensoryArchive(tmp_path)
    _store(
        archive, sequence=1, timestamp=10, source="camera-0",
        metadata={"sensor_modality": "camera"},
    )
    screen = _store(
        archive, sequence=2, timestamp=20, source="display-0",
        metadata={"sensor_modality": "screen"},
    )

    result = _adapter(archive).replay(
        episode_id="episode-1", modality=SensorModality.SCREEN,
    )

    assert result.event_ids == (screen.event_id,)
    assert all(item.packet.modality is SensorModality.SCREEN for item in result.events)


def test_replay_rejects_missing_original_modality_provenance(tmp_path):
    archive = MultimodalSensoryArchive(tmp_path)
    _store(archive, metadata={"sensor_modality": None})

    with pytest.raises(ValueError, match="no valid original sensor_modality"):
        _adapter(archive).replay(episode_id="episode-1")


def test_replay_rejects_archive_index_and_original_modality_mismatch(tmp_path):
    archive = MultimodalSensoryArchive(tmp_path)
    _store(archive, modality="audio", metadata={"sensor_modality": "screen"})

    with pytest.raises(ValueError, match="conflicts with its archive index"):
        _adapter(archive).replay(episode_id="episode-1")


def test_replay_requires_an_explicit_decoder_for_each_modality(tmp_path):
    archive = MultimodalSensoryArchive(tmp_path)
    _store(archive, metadata={"sensor_modality": "camera"})

    with pytest.raises(KeyError, match="no payload decoder registered"):
        _adapter(archive).replay(episode_id="episode-1")
