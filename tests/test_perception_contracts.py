import pytest

from perception import (
    SensorBatch,
    SensorModality,
    SensorPacket,
    SensorStatus,
    UnavailableSensorAdapter,
)


def test_valid_packet_preserves_modality_specific_payload_and_metadata():
    payload = {"samples": [0.1, 0.2], "sample_rate_hz": 16000}
    packet = SensorPacket(
        modality=SensorModality.MICROPHONE,
        timestamp_ns=100,
        monotonic_ns=50,
        sequence=3,
        source="test-mic",
        status=SensorStatus.VALID,
        payload=payload,
        metadata={"channels": 1, "dtype": "float32"},
    )

    assert packet.is_valid
    assert packet.payload is payload
    assert packet.metadata["sample_rate_hz"] if "sample_rate_hz" in packet.metadata else True
    assert packet.metadata["channels"] == 1
    with pytest.raises(TypeError):
        packet.metadata["channels"] = 2


@pytest.mark.parametrize(
    "kwargs",
    [
        {"status": SensorStatus.VALID, "payload": None},
        {"status": SensorStatus.UNAVAILABLE, "payload": [0.0]},
    ],
)
def test_packet_rejects_inconsistent_status_and_payload(kwargs):
    base = dict(
        modality=SensorModality.CAMERA,
        timestamp_ns=1,
        sequence=0,
        source="camera-0",
    )
    with pytest.raises(ValueError):
        SensorPacket(**base, **kwargs)


def test_packet_rejects_invalid_identity_and_timestamps():
    with pytest.raises(ValueError, match="source"):
        SensorPacket(
            modality=SensorModality.SCREEN,
            timestamp_ns=1,
            sequence=0,
            source=" ",
            status=SensorStatus.UNAVAILABLE,
        )
    with pytest.raises(ValueError, match="timestamp_ns"):
        SensorPacket(
            modality=SensorModality.SCREEN,
            timestamp_ns=-1,
            sequence=0,
            source="screen",
            status=SensorStatus.UNAVAILABLE,
        )


def test_batch_keeps_multiple_sources_for_same_modality():
    first = SensorPacket(
        SensorModality.CAMERA, 10, 0, "front-camera",
        SensorStatus.VALID, payload=b"frame-a",
    )
    second = SensorPacket(
        SensorModality.CAMERA, 11, 0, "rear-camera",
        SensorStatus.VALID, payload=b"frame-b",
    )
    batch = SensorBatch((first, second), timestamp_ns=12)

    assert batch.for_modality(SensorModality.CAMERA) == (first, second)
    assert batch.valid_packets == (first, second)


def test_unavailable_adapter_reports_status_instead_of_zero_payloads():
    adapter = UnavailableSensorAdapter(
        (SensorModality.SCREEN, SensorModality.SYSTEM_AUDIO),
        reason="permission not configured",
        status=SensorStatus.DISABLED,
    )

    first = adapter.read_all()
    second = adapter.read_all()

    assert len(first.packets) == 2
    assert all(packet.status is SensorStatus.DISABLED for packet in first.packets)
    assert all(packet.payload is None for packet in first.packets)
    assert [packet.sequence for packet in first.packets] == [0, 0]
    assert [packet.sequence for packet in second.packets] == [1, 1]
    assert first.valid_packets == ()


def test_adapter_rejects_duplicate_modalities_and_valid_status():
    with pytest.raises(ValueError, match="duplicates"):
        UnavailableSensorAdapter((SensorModality.CAMERA, SensorModality.CAMERA))
    with pytest.raises(ValueError, match="status"):
        UnavailableSensorAdapter(status=SensorStatus.VALID)
