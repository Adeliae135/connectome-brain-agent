import pytest
from perception import PlatformSensorAdapter, SensorModality, SensorStatus

def test_platform_adapter_captures_payload_and_metadata():
    adapter = PlatformSensorAdapter({SensorModality.CAMERA: lambda: (b"frame", {"shape": (2, 2, 3)}), SensorModality.MICROPHONE: lambda: b"waveform"})
    batch = adapter.read_all()
    camera = batch.for_modality(SensorModality.CAMERA)[0]
    microphone = batch.for_modality(SensorModality.MICROPHONE)[0]
    screen = batch.for_modality(SensorModality.SCREEN)[0]
    system_audio = batch.for_modality(SensorModality.SYSTEM_AUDIO)[0]
    assert camera.status is SensorStatus.VALID and camera.payload == b"frame"
    assert camera.metadata["shape"] == (2, 2, 3)
    assert microphone.status is SensorStatus.VALID and microphone.payload == b"waveform"
    assert screen.status is SensorStatus.UNAVAILABLE and screen.payload is None
    assert system_audio.status is SensorStatus.UNAVAILABLE

def test_platform_adapter_reports_permission_and_capture_errors():
    def denied(): raise PermissionError("camera permission denied")
    def broken(): raise OSError("device disconnected")
    batch = PlatformSensorAdapter({SensorModality.CAMERA: denied, SensorModality.MICROPHONE: broken}).read_all()
    assert batch.for_modality(SensorModality.CAMERA)[0].status is SensorStatus.PERMISSION_DENIED
    assert batch.for_modality(SensorModality.MICROPHONE)[0].status is SensorStatus.CAPTURE_ERROR

def test_platform_adapter_never_turns_empty_capture_into_valid_data():
    packet = PlatformSensorAdapter({SensorModality.CAMERA: lambda: None}).read_all().for_modality(SensorModality.CAMERA)[0]
    assert packet.status is SensorStatus.CAPTURE_ERROR and packet.payload is None

def test_platform_adapter_sequence_increments_per_modality():
    adapter = PlatformSensorAdapter({SensorModality.CAMERA: lambda: b"frame"})
    first = adapter.read_all().for_modality(SensorModality.CAMERA)[0]
    second = adapter.read_all().for_modality(SensorModality.CAMERA)[0]
    assert (first.sequence, second.sequence) == (0, 1)

def test_platform_adapter_rejects_invalid_capturer_configuration():
    with pytest.raises(TypeError): PlatformSensorAdapter({"camera": lambda: b"frame"})
    with pytest.raises(TypeError): PlatformSensorAdapter({SensorModality.CAMERA: None})