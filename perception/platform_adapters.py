"""Optional hardware-backed perception adapters.

Capture dependencies are imported lazily so headless and CPU-only installs
remain importable. System loopback audio is intentionally injectable.
"""
from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping
import platform
import time
from typing import Any

from .contracts import SensorBatch, SensorModality, SensorPacket, SensorStatus

CaptureFunction = Callable[[], Any]


def _capture_screen() -> tuple[Any, dict[str, Any]]:
    import mss
    import numpy as np

    with mss.mss() as capture:
        monitors = capture.monitors
        if len(monitors) < 2:
            raise RuntimeError("no display monitor is available")
        frame = np.asarray(capture.grab(monitors[1]))[:, :, :3].copy()
    return frame, {"shape": tuple(frame.shape), "dtype": str(frame.dtype), "channel_order": "BGR"}


def _capture_camera(index: int = 0) -> tuple[Any, dict[str, Any]]:
    import cv2
    device = cv2.VideoCapture(index)
    try:
        if not device.isOpened():
            raise RuntimeError(f"camera device {index} could not be opened")
        ok, frame = device.read()
        if not ok or frame is None:
            raise RuntimeError(f"camera device {index} returned no frame")
        return frame, {"shape": tuple(frame.shape), "dtype": str(frame.dtype), "channel_order": "BGR", "device_index": index}
    finally:
        device.release()


def _capture_microphone(duration_seconds: float = 0.1, sample_rate_hz: int = 16000, channels: int = 1) -> tuple[Any, dict[str, Any]]:
    import sounddevice as sd
    if duration_seconds <= 0 or sample_rate_hz <= 0 or channels <= 0:
        raise ValueError("audio duration, sample rate, and channels must be positive")
    frames = max(1, round(duration_seconds * sample_rate_hz))
    samples = sd.rec(frames, samplerate=sample_rate_hz, channels=channels, dtype="float32", blocking=True)
    return samples, {"shape": tuple(samples.shape), "dtype": str(samples.dtype), "sample_rate_hz": sample_rate_hz, "channels": channels, "duration_seconds": frames / sample_rate_hz}


class PlatformSensorAdapter:
    """Capture configured modalities and report per-device failures explicitly.

    Custom capture functions may return a payload or a (payload, metadata) pair.
    They are synchronous and should run in a worker thread.
    """

    def __init__(self, capturers: Mapping[SensorModality, CaptureFunction] | None = None, *, sources: Mapping[SensorModality, str] | None = None) -> None:
        self._capturers = dict(capturers or {})
        self._sources = dict(sources or {})
        self._sequences = {modality: 0 for modality in SensorModality}
        for modality, capture in self._capturers.items():
            if not isinstance(modality, SensorModality):
                raise TypeError("capturer keys must be SensorModality values")
            if not callable(capture):
                raise TypeError("capturers must be callable")
        for modality, source in self._sources.items():
            if not isinstance(modality, SensorModality):
                raise TypeError("source keys must be SensorModality values")
            if not isinstance(source, str) or not source.strip():
                raise ValueError("source identifiers must be non-empty strings")

    @classmethod
    def default(cls, *, camera_index: int = 0, audio_duration_seconds: float = 0.1, audio_sample_rate_hz: int = 16000, audio_channels: int = 1, system_audio_capture: CaptureFunction | None = None) -> "PlatformSensorAdapter":
        """Configure screen, camera, microphone, and optional true loopback.

        System audio must be supplied by an OS/device-specific backend. It is
        never silently substituted with microphone input.
        """
        capturers: dict[SensorModality, CaptureFunction] = {
            SensorModality.SCREEN: _capture_screen,
            SensorModality.CAMERA: lambda: _capture_camera(camera_index),
            SensorModality.MICROPHONE: lambda: _capture_microphone(audio_duration_seconds, audio_sample_rate_hz, audio_channels),
        }
        if system_audio_capture is not None:
            capturers[SensorModality.SYSTEM_AUDIO] = system_audio_capture
        return cls(capturers)

    @property
    def configured_modalities(self) -> tuple[SensorModality, ...]:
        """Modalities with configured capture callbacks, in registration order."""
        return tuple(self._capturers)

    def read_modalities(self, modalities: Iterable[SensorModality]) -> SensorBatch:
        """Capture only the requested modalities, avoiding unselected device I/O."""
        requested = tuple(modalities)
        if any(not isinstance(modality, SensorModality) for modality in requested):
            raise TypeError("modalities must contain only SensorModality values")
        if len(set(requested)) != len(requested):
            raise ValueError("modalities must not contain duplicates")
        packets = []
        host = platform.system().lower() or "unknown"
        for modality in requested:
            sequence = self._sequences[modality]
            self._sequences[modality] = sequence + 1
            source = self._sources.get(modality, f"{host}:{modality.value}")
            capture = self._capturers.get(modality)
            if capture is None:
                packets.append(SensorPacket.unavailable(modality, source=source, sequence=sequence, status=SensorStatus.UNAVAILABLE, error="no capture backend is configured for this modality", metadata={"host_platform": host}))
                continue
            timestamp_ns = time.time_ns()
            monotonic_ns = time.monotonic_ns()
            try:
                result = capture()
                if isinstance(result, tuple) and len(result) == 2 and isinstance(result[1], Mapping):
                    payload, metadata = result
                else:
                    payload, metadata = result, {}
                if payload is None:
                    raise RuntimeError("capture backend returned an empty payload")
                packet = SensorPacket(modality=modality, timestamp_ns=timestamp_ns, monotonic_ns=monotonic_ns, sequence=sequence, source=source, status=SensorStatus.VALID, payload=payload, metadata={"host_platform": host, **dict(metadata)})
            except PermissionError as exc:
                packet = SensorPacket(modality=modality, timestamp_ns=timestamp_ns, monotonic_ns=monotonic_ns, sequence=sequence, source=source, status=SensorStatus.PERMISSION_DENIED, metadata={"host_platform": host}, error=str(exc) or "permission denied")
            except (ImportError, ModuleNotFoundError) as exc:
                packet = SensorPacket(modality=modality, timestamp_ns=timestamp_ns, monotonic_ns=monotonic_ns, sequence=sequence, source=source, status=SensorStatus.UNAVAILABLE, metadata={"host_platform": host}, error=f"capture dependency unavailable: {exc}")
            except Exception as exc:
                packet = SensorPacket(modality=modality, timestamp_ns=timestamp_ns, monotonic_ns=monotonic_ns, sequence=sequence, source=source, status=SensorStatus.CAPTURE_ERROR, metadata={"host_platform": host}, error=f"{type(exc).__name__}: {exc}")
            packets.append(packet)
        return SensorBatch(tuple(packets), timestamp_ns=time.time_ns())

    def read_all(self) -> SensorBatch:
        """Capture every known modality; compatibility wrapper."""
        return self.read_modalities(tuple(SensorModality))