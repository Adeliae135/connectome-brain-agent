"""Opt-in, timestamped raw sensor capture adapters.

Capture is disabled by default. This module records acquisition facts only; it
does not embed, interpret, or train on raw observations. Optional OS/device
libraries are imported only when the corresponding capture is enabled.
"""
from __future__ import annotations

from collections.abc import Callable, Mapping
import platform
import threading
import time
from typing import Any

from .contracts import SensorBatch, SensorModality, SensorPacket, SensorStatus


_CAPTURE_MODALITIES = (
    SensorModality.SCREEN,
    SensorModality.CAMERA,
    SensorModality.MICROPHONE,
    SensorModality.SYSTEM_AUDIO,
)


class PlatformMultimodalCaptureAdapter:
    """Capture raw screen, camera, microphone, and optional system-audio packets.

    All capture flags default to False. A caller must explicitly enable each
    modality. The adapter never substitutes zero tensors for failed or disabled
    devices. System/loopback audio is injected by an OS-specific reader because
    its device and permission model differs across Windows and macOS.
    """

    def __init__(
        self,
        *,
        screen_enabled: bool = False,
        camera_enabled: bool = False,
        microphone_enabled: bool = False,
        system_audio_enabled: bool = False,
        readers: Mapping[SensorModality, Callable[[], Any]] | None = None,
        screen_monitor: int = 1,
        camera_index: int = 0,
        sample_rate_hz: int = 16_000,
        audio_samples: int = 1_600,
    ) -> None:
        flags = {
            SensorModality.SCREEN: screen_enabled,
            SensorModality.CAMERA: camera_enabled,
            SensorModality.MICROPHONE: microphone_enabled,
            SensorModality.SYSTEM_AUDIO: system_audio_enabled,
        }
        if any(type(value) is not bool for value in flags.values()):
            raise TypeError("capture flags must be booleans")
        if isinstance(screen_monitor, bool) or not isinstance(screen_monitor, int) or screen_monitor < 1:
            raise ValueError("screen_monitor must be a positive monitor index")
        if isinstance(camera_index, bool) or not isinstance(camera_index, int) or camera_index < 0:
            raise ValueError("camera_index must be a non-negative integer")
        if isinstance(sample_rate_hz, bool) or not isinstance(sample_rate_hz, int) or sample_rate_hz < 1:
            raise ValueError("sample_rate_hz must be a positive integer")
        if isinstance(audio_samples, bool) or not isinstance(audio_samples, int) or audio_samples < 1:
            raise ValueError("audio_samples must be a positive integer")

        normalized: dict[SensorModality, Callable[[], Any]] = {}
        for modality, reader in (readers or {}).items():
            if modality not in _CAPTURE_MODALITIES:
                raise ValueError(f"unsupported capture modality: {modality!r}")
            if not callable(reader):
                raise TypeError(f"reader for {modality.value} must be callable")
            normalized[modality] = reader

        self._enabled = flags
        self._readers = normalized
        self.screen_monitor = screen_monitor
        self.camera_index = camera_index
        self.sample_rate_hz = sample_rate_hz
        self.audio_samples = audio_samples
        self._sequences = {modality: 0 for modality in _CAPTURE_MODALITIES}
        self._sequence_lock = threading.Lock()

    def _screen(self):
        import mss
        import numpy as np

        with mss.mss() as capture:
            if self.screen_monitor >= len(capture.monitors):
                raise ValueError(f"screen monitor index {self.screen_monitor} is unavailable")
            bgra = np.asarray(capture.grab(capture.monitors[self.screen_monitor]))
        if bgra.ndim != 3 or bgra.shape[-1] < 3:
            raise ValueError("screen capture returned an invalid pixel array")
        rgb = np.ascontiguousarray(bgra[:, :, :3][:, :, ::-1])
        return rgb, "mss:monitor-" + str(self.screen_monitor), {
            "representation": "raw_pixels", "color_space": "RGB", "layout": "HWC"
        }

    def _camera(self):
        import cv2

        capture = cv2.VideoCapture(self.camera_index)
        try:
            if not capture.isOpened():
                raise RuntimeError(f"camera device {self.camera_index} could not be opened")
            ok, bgr = capture.read()
            if not ok or bgr is None:
                raise RuntimeError("camera returned no frame")
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            return rgb, "opencv:camera-" + str(self.camera_index), {
                "representation": "raw_pixels", "color_space": "RGB", "layout": "HWC"
            }
        finally:
            capture.release()

    def _microphone(self):
        import numpy as np
        import sounddevice as sd

        recording = sd.rec(
            self.audio_samples,
            samplerate=self.sample_rate_hz,
            channels=1,
            dtype="float32",
            blocking=True,
        )
        audio = np.asarray(recording, dtype=np.float32).reshape(-1).copy()
        if audio.size != self.audio_samples:
            raise ValueError("microphone returned an unexpected sample count")
        return audio, "sounddevice:default-input", {
            "representation": "raw_audio",
            "sample_rate_hz": self.sample_rate_hz,
            "channels": 1,
            "dtype": "float32",
        }

    def _capture(self, modality: SensorModality):
        reader = self._readers.get(modality)
        if reader is not None:
            payload = reader()
            if payload is None:
                raise ValueError("capture reader returned no payload")
            return payload, "injected:" + modality.value, {"capture_mode": "injected"}
        if modality is SensorModality.SCREEN:
            return self._screen()
        if modality is SensorModality.CAMERA:
            return self._camera()
        if modality is SensorModality.MICROPHONE:
            return self._microphone()
        raise NotImplementedError(
            f"system-audio loopback capture requires an OS-specific reader on {platform.system()}"
        )

    def _packet(self, modality: SensorModality) -> SensorPacket:
        with self._sequence_lock:
            sequence = self._sequences[modality]
            self._sequences[modality] = sequence + 1
        source = "disabled:" + modality.value
        metadata = {}
        error = None
        payload = None

        if not self._enabled[modality]:
            status = SensorStatus.DISABLED
            error = "capture disabled by configuration"
        elif modality is SensorModality.SYSTEM_AUDIO and modality not in self._readers:
            status = SensorStatus.UNAVAILABLE
            source = platform.system() + ":loopback-unconfigured"
            error = "system-audio loopback reader is not configured"
        else:
            try:
                payload, source, metadata = self._capture(modality)
                status = SensorStatus.VALID
            except PermissionError as exc:
                status = SensorStatus.PERMISSION_DENIED
                source = self._source_for(modality)
                error = f"{type(exc).__name__}: {exc}"
            except (ImportError, NotImplementedError) as exc:
                status = SensorStatus.UNAVAILABLE
                source = self._source_for(modality)
                error = f"{type(exc).__name__}: {exc}"
            except Exception as exc:
                status = SensorStatus.CAPTURE_ERROR
                source = self._source_for(modality)
                error = f"{type(exc).__name__}: {exc}"

        return SensorPacket(
            modality=modality,
            timestamp_ns=time.time_ns(),
            monotonic_ns=time.monotonic_ns(),
            sequence=sequence,
            source=source,
            status=status,
            payload=payload,
            metadata=metadata,
            error=error,
        )

    @staticmethod
    def _source_for(self, modality: SensorModality) -> str:
        if modality in self._readers:
            return "injected:" + modality.value
        return {
            SensorModality.SCREEN: "mss:primary-display",
            SensorModality.CAMERA: "opencv:camera",
            SensorModality.MICROPHONE: "sounddevice:default-input",
            SensorModality.SYSTEM_AUDIO: platform.system() + ":loopback",
        }[modality]

    def read_all(self) -> SensorBatch:
        """Capture one cycle, returning explicit status packets for every modality."""
        packets = tuple(self._packet(modality) for modality in _CAPTURE_MODALITIES)
        return SensorBatch(packets=packets, timestamp_ns=time.time_ns())


__all__ = ["PlatformMultimodalCaptureAdapter"]
