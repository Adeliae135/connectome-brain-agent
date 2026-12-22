import numpy as np

from perception.contracts import SensorModality, SensorStatus
from perception.capture_adapters import PlatformMultimodalCaptureAdapter


def by_modality(batch):
    return {packet.modality: packet for packet in batch.packets}


def test_capture_is_opt_in_and_disabled_inputs_are_explicit():
    adapter = PlatformMultimodalCaptureAdapter()
    first = by_modality(adapter.read_all())
    second = by_modality(adapter.read_all())

    assert set(first) == {
        SensorModality.SCREEN,
        SensorModality.CAMERA,
        SensorModality.MICROPHONE,
        SensorModality.SYSTEM_AUDIO,
    }
    for modality in first:
        assert first[modality].status is SensorStatus.DISABLED
        assert first[modality].payload is None
        assert first[modality].sequence == 0
        assert second[modality].sequence == 1


def test_injected_readers_produce_raw_timestamped_packets():
    screen = np.zeros((12, 16, 3), dtype=np.uint8)
    camera = np.ones((8, 10, 3), dtype=np.uint8)
    microphone = np.linspace(-1.0, 1.0, 64, dtype=np.float32)
    system_audio = np.linspace(0.5, -0.5, 128, dtype=np.float32)
    adapter = PlatformMultimodalCaptureAdapter(
        screen_enabled=True,
        camera_enabled=True,
        microphone_enabled=True,
        system_audio_enabled=True,
        readers={
            SensorModality.SCREEN: lambda: screen,
            SensorModality.CAMERA: lambda: camera,
            SensorModality.MICROPHONE: lambda: microphone,
            SensorModality.SYSTEM_AUDIO: lambda: system_audio,
        },
    )

    packets = by_modality(adapter.read_all())
    for modality, expected in (
        (SensorModality.SCREEN, screen),
        (SensorModality.CAMERA, camera),
        (SensorModality.MICROPHONE, microphone),
        (SensorModality.SYSTEM_AUDIO, system_audio),
    ):
        packet = packets[modality]
        assert packet.status is SensorStatus.VALID
        assert packet.payload is expected
        assert packet.timestamp_ns > 0
        assert packet.monotonic_ns > 0
        assert packet.sequence == 0
        assert packet.source == f"injected:{modality.value}"


def test_capture_failures_are_not_replaced_with_zero_observations():
    def denied():
        raise PermissionError("OS permission denied")

    def broken():
        raise RuntimeError("device disconnected")

    adapter = PlatformMultimodalCaptureAdapter(
        screen_enabled=True,
        camera_enabled=True,
        microphone_enabled=True,
        readers={
            SensorModality.SCREEN: denied,
            SensorModality.CAMERA: broken,
            SensorModality.MICROPHONE: lambda: None,
        },
    )
    packets = by_modality(adapter.read_all())

    assert packets[SensorModality.SCREEN].status is SensorStatus.PERMISSION_DENIED
    assert packets[SensorModality.CAMERA].status is SensorStatus.CAPTURE_ERROR
    assert packets[SensorModality.MICROPHONE].status is SensorStatus.CAPTURE_ERROR
    for modality in (SensorModality.SCREEN, SensorModality.CAMERA, SensorModality.MICROPHONE):
        assert packets[modality].payload is None
        assert packets[modality].error


def test_system_audio_is_unavailable_until_platform_loopback_reader_is_supplied():
    adapter = PlatformMultimodalCaptureAdapter(system_audio_enabled=True)
    packet = by_modality(adapter.read_all())[SensorModality.SYSTEM_AUDIO]

    assert packet.status is SensorStatus.UNAVAILABLE
    assert packet.payload is None
    assert "loopback reader is not configured" in packet.error


def test_capture_configuration_rejects_invalid_flags_and_readers():
    try:
        PlatformMultimodalCaptureAdapter(screen_enabled=1)
    except TypeError as exc:
        assert "booleans" in str(exc)
    else:
        raise AssertionError("non-boolean capture flag was accepted")

    try:
        PlatformMultimodalCaptureAdapter(
            readers={SensorModality.SCREEN: "not-callable"}
        )
    except TypeError as exc:
        assert "callable" in str(exc)
    else:
        raise AssertionError("non-callable capture reader was accepted")


def test_capture_adapter_is_exported_from_perception_package():
    from perception import PlatformMultimodalCaptureAdapter as PublicAdapter
    from perception.capture_adapters import PlatformMultimodalCaptureAdapter

    assert PublicAdapter is PlatformMultimodalCaptureAdapter
