import numpy as np
import pytest
import torch

from memory.long_term_memory import LongTermMemory
from memory.multimodal_ingestion import MultimodalMemoryIngestor
from memory.multimodal_sensory_archive import MultimodalSensoryArchive
from perception.alignment import TimestampedSensorWindowAssembler
from perception.audio import AudioSensorEncoder, SelfSupervisedAudioEncoder
from perception.contracts import SensorBatch, SensorModality, SensorPacket, SensorStatus
from perception.vision import SelfSupervisedVisionEncoder, VisionSensorEncoder


def _packet(modality, timestamp, sequence, payload, metadata, source):
    return SensorPacket(
        modality=modality,
        timestamp_ns=timestamp,
        sequence=sequence,
        source=source,
        status=SensorStatus.VALID,
        payload=payload,
        metadata=metadata,
    )


def test_ingestor_archives_every_packet_and_persists_vision_audio_embeddings(tmp_path):
    archive = MultimodalSensoryArchive(tmp_path / "raw")
    features = LongTermMemory(tmp_path / "features")
    vision_model = SelfSupervisedVisionEncoder(embedding_dim=12, image_size=16)
    audio_model = SelfSupervisedAudioEncoder(embedding_dim=10, window_samples=512)
    ingestor = MultimodalMemoryIngestor(
        archive,
        features,
        vision_encoder=VisionSensorEncoder(vision_model, image_size=16),
        audio_encoder=AudioSensorEncoder(audio_model, window_samples=512),
        association_window_ns=20,
        encoder_versions={"vision": "test-v1", "audio": "test-v2"},
    )
    packets = (
        _packet(
            SensorModality.SCREEN, 100, 1,
            np.zeros((20, 20, 3), dtype=np.uint8),
            {"channel_order": "RGB"}, "screen-0",
        ),
        _packet(
            SensorModality.MICROPHONE, 110, 2,
            np.zeros(512, dtype=np.float32),
            {"sample_rate_hz": 16000}, "mic-0",
        ),
    )
    assembler = TimestampedSensorWindowAssembler(
        window_duration_ns=100,
        required_modalities=(SensorModality.SCREEN, SensorModality.MICROPHONE),
    )
    assert assembler.ingest(SensorBatch(packets, timestamp_ns=120)) == 2
    window = assembler.build_window(end_timestamp_ns=120)

    result = ingestor.ingest(window, episode_id="episode-1")

    assert len(result.sensory_events) == 2
    assert len(result.encoded_records) == 2
    assert len(result.associations) == 1
    assert result.associations[0].relation == "temporally_coincident"
    assert result.skipped_invalid_packets == 0

    by_modality = {event.metadata["sensor_modality"]: event for event in result.sensory_events}
    screen_event = by_modality["screen"]
    audio_event = by_modality["microphone"]
    assert archive.load_payload(screen_event.event_id) == packets[0].payload.tobytes()
    assert archive.load_payload(audio_event.event_id) == packets[1].payload.tobytes()

    for encoded in result.encoded_records:
        restored = features.load_tensor(encoded.memory_record.memory_id)
        assert restored.ndim == 1
        assert torch.isfinite(restored).all()
        assert encoded.memory_record.metadata["source_event_id"] == encoded.source_event_id
        assert encoded.memory_record.metadata["episode_id"] == "episode-1"


def test_ingestor_keeps_raw_observation_when_no_encoder_is_configured(tmp_path):
    archive = MultimodalSensoryArchive(tmp_path / "raw")
    features = LongTermMemory(tmp_path / "features")
    packet = _packet(
        SensorModality.CAMERA, 50, 1,
        np.zeros((16, 16, 3), dtype=np.uint8),
        {"channel_order": "RGB"}, "camera-0",
    )
    assembler = TimestampedSensorWindowAssembler(
        window_duration_ns=100,
        required_modalities=(SensorModality.CAMERA,),
    )
    assembler.ingest(SensorBatch((packet,), timestamp_ns=51))
    window = assembler.build_window(end_timestamp_ns=51)

    result = MultimodalMemoryIngestor(archive, features).ingest(
        window, episode_id="raw-only",
    )

    assert len(result.sensory_events) == 1
    assert result.encoded_records == ()
    assert features.stats().record_count == 0
    assert archive.load_payload(result.sensory_events[0].event_id) == packet.payload.tobytes()


def test_ingestor_does_not_encode_invalid_sensor_packets(tmp_path):
    archive = MultimodalSensoryArchive(tmp_path / "raw")
    features = LongTermMemory(tmp_path / "features")
    invalid = SensorPacket.unavailable(
        SensorModality.MICROPHONE, source="mic", sequence=1,
        status=SensorStatus.PERMISSION_DENIED,
    )
    assembler = TimestampedSensorWindowAssembler(
        window_duration_ns=1_000_000_000,
        required_modalities=(SensorModality.MICROPHONE,),
    )
    assembler.ingest(SensorBatch((invalid,)))
    window = assembler.build_window(end_timestamp_ns=invalid.timestamp_ns)

    result = MultimodalMemoryIngestor(archive, features).ingest(
        window, episode_id="invalid",
    )

    assert result.sensory_events == ()
    assert result.encoded_records == ()
    assert result.skipped_invalid_packets == 1
    assert tuple(archive.iter_events(limit=10)) == ()


def test_ingestor_rejects_unsupported_payload_objects(tmp_path):
    archive = MultimodalSensoryArchive(tmp_path / "raw")
    features = LongTermMemory(tmp_path / "features")
    packet = _packet(
        SensorModality.SCREEN, 1, 1, object(),
        {"channel_order": "RGB"}, "screen-0",
    )
    assembler = TimestampedSensorWindowAssembler(
        window_duration_ns=10,
        required_modalities=(SensorModality.SCREEN,),
    )
    assembler.ingest(SensorBatch((packet,), timestamp_ns=2))
    window = assembler.build_window(end_timestamp_ns=2)

    with pytest.raises(TypeError, match="payload"):
        MultimodalMemoryIngestor(archive, features).ingest(
            window, episode_id="bad-payload",
        )
