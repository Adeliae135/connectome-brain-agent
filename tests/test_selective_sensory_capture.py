from perception.contracts import SensorModality, SensorStatus
from perception.platform_adapters import PlatformSensorAdapter


def test_read_modalities_invokes_only_selected_capturers():
    calls = []
    adapter = PlatformSensorAdapter({
        SensorModality.SCREEN: lambda: calls.append("screen") or b"frame",
        SensorModality.MICROPHONE: lambda: calls.append("microphone") or b"audio",
    })
    batch = adapter.read_modalities([SensorModality.MICROPHONE])
    assert calls == ["microphone"]
    assert [packet.modality for packet in batch.packets] == [SensorModality.MICROPHONE]
    assert batch.packets[0].status is SensorStatus.VALID
    assert batch.packets[0].sequence == 0


def test_read_modalities_does_not_advance_unselected_sequences():
    adapter = PlatformSensorAdapter({
        SensorModality.SCREEN: lambda: b"frame",
        SensorModality.CAMERA: lambda: b"camera",
    })
    first = adapter.read_modalities([SensorModality.SCREEN])
    second = adapter.read_modalities([SensorModality.CAMERA, SensorModality.SCREEN])
    assert first.packets[0].sequence == 0
    assert second.packets[0].sequence == 0
    assert second.packets[1].sequence == 1


def test_read_modalities_reports_unconfigured_requested_sensor_only():
    adapter = PlatformSensorAdapter({SensorModality.SCREEN: lambda: b"frame"})
    batch = adapter.read_modalities([SensorModality.SYSTEM_AUDIO])
    assert len(batch.packets) == 1
    assert batch.packets[0].modality is SensorModality.SYSTEM_AUDIO
    assert batch.packets[0].status is SensorStatus.UNAVAILABLE


def test_read_modalities_rejects_invalid_and_duplicate_modalities():
    import pytest
    adapter = PlatformSensorAdapter()
    with pytest.raises(TypeError):
        adapter.read_modalities(["screen"])
    with pytest.raises(ValueError):
        adapter.read_modalities([SensorModality.SCREEN, SensorModality.SCREEN])


def test_read_all_remains_compatible_with_all_modalities():
    adapter = PlatformSensorAdapter({SensorModality.SCREEN: lambda: b"frame"})
    batch = adapter.read_all()
    assert tuple(packet.modality for packet in batch.packets) == tuple(SensorModality)
