"""Explicit operating-system system-audio loopback capture backends.

The Windows backend captures the WASAPI render endpoint through
PyAudioWPatch. The macOS backend captures an explicitly selected virtual
input device (for example BlackHole); it never guesses or falls back to a
physical microphone.

Both backends are synchronous callables intended for PlatformSensorAdapter.
Optional audio dependencies are imported only when capture is requested.
"""
from __future__ import annotations

import platform
from typing import Any


class WindowsWasapiLoopbackCapture:
    """Capture the default or explicitly selected Windows WASAPI loopback.

    Install the optional dependency with:
        python -m pip install PyAudioWPatch

    The optional device_index must identify a WASAPI loopback device, not a
    normal input device. If omitted, PyAudioWPatch's default loopback endpoint
    is used.
    """

    def __init__(
        self,
        *,
        duration_seconds: float = 0.1,
        sample_rate_hz: int | None = None,
        channels: int = 2,
        device_index: int | None = None,
    ) -> None:
        if duration_seconds <= 0:
            raise ValueError("duration_seconds must be positive")
        if sample_rate_hz is not None and sample_rate_hz <= 0:
            raise ValueError("sample_rate_hz must be positive")
        if channels <= 0:
            raise ValueError("channels must be positive")
        if device_index is not None and device_index < 0:
            raise ValueError("device_index must be non-negative")
        self.duration_seconds = float(duration_seconds)
        self.sample_rate_hz = sample_rate_hz
        self.channels = int(channels)
        self.device_index = device_index

    def __call__(self) -> tuple[Any, dict[str, Any]]:
        if platform.system() != "Windows":
            raise RuntimeError("WASAPI loopback capture is available only on Windows")

        try:
            import numpy as np
            import pyaudiowpatch as pyaudio
        except ImportError as exc:
            raise ImportError(
                "Windows loopback requires the optional PyAudioWPatch package"
            ) from exc

        audio = pyaudio.PyAudio()
        stream = None
        try:
            if self.device_index is None:
                device = audio.get_default_wasapi_loopback()
            else:
                device = audio.get_device_info_by_index(self.device_index)
                if not device.get("isLoopbackDevice", False):
                    raise ValueError(
                        "device_index must identify a WASAPI loopback device"
                    )

            max_channels = int(device.get("maxInputChannels", 0))
            if self.channels > max_channels:
                raise ValueError(
                    f"requested {self.channels} channels but loopback device "
                    f"supports {max_channels}"
                )

            sample_rate = self.sample_rate_hz or int(device["defaultSampleRate"])
            frames = max(1, round(self.duration_seconds * sample_rate))
            stream = audio.open(
                format=pyaudio.paInt16,
                channels=self.channels,
                rate=sample_rate,
                input=True,
                input_device_index=int(device["index"]),
                frames_per_buffer=frames,
            )
            raw = stream.read(frames, exception_on_overflow=False)
            samples = np.frombuffer(raw, dtype=np.int16).astype(np.float32)
            samples /= 32768.0
            samples = samples.reshape(-1, self.channels)
            return samples, {
                "backend": "windows_wasapi_loopback",
                "device_name": str(device.get("name", "WASAPI loopback")),
                "device_index": int(device["index"]),
                "sample_rate_hz": sample_rate,
                "channels": self.channels,
                "duration_seconds": len(samples) / sample_rate,
                "dtype": "float32",
                "sample_format": "normalized_pcm",
            }
        finally:
            try:
                if stream is not None:
                    try:
                        stream.stop_stream()
                    finally:
                        stream.close()
            finally:
                audio.terminate()


class MacOSVirtualLoopbackCapture:
    """Capture system audio routed to an explicitly selected virtual device.

    Install a virtual audio driver such as BlackHole separately, configure
    macOS audio output to route to it (or to a Multi-Output Device), then pass
    that device's sounddevice input index. The expected_device_name guard
    prevents accidental selection of a physical microphone.

    Install the optional dependency with:
        python -m pip install sounddevice
    """

    def __init__(
        self,
        *,
        device_index: int,
        expected_device_name: str = "BlackHole",
        duration_seconds: float = 0.1,
        sample_rate_hz: int | None = None,
        channels: int = 2,
    ) -> None:
        if device_index < 0:
            raise ValueError("device_index must be non-negative")
        if not expected_device_name or not expected_device_name.strip():
            raise ValueError("expected_device_name must be non-empty")
        if duration_seconds <= 0 or channels <= 0:
            raise ValueError("duration and channels must be positive")
        if sample_rate_hz is not None and sample_rate_hz <= 0:
            raise ValueError("sample_rate_hz must be positive")
        self.device_index = int(device_index)
        self.expected_device_name = expected_device_name.strip()
        self.duration_seconds = float(duration_seconds)
        self.sample_rate_hz = sample_rate_hz
        self.channels = int(channels)

    def __call__(self) -> tuple[Any, dict[str, Any]]:
        if platform.system() != "Darwin":
            raise RuntimeError(
                "virtual-device loopback capture is configured for macOS only"
            )

        try:
            import sounddevice as sd
        except ImportError as exc:
            raise ImportError(
                "macOS virtual loopback requires the optional sounddevice package"
            ) from exc

        device = sd.query_devices(self.device_index, "input")
        device_name = str(device.get("name", ""))
        if self.expected_device_name.casefold() not in device_name.casefold():
            raise ValueError(
                f"selected input device {device_name!r} does not contain the "
                f"expected virtual-device name {self.expected_device_name!r}"
            )
        max_channels = int(device.get("max_input_channels", 0))
        if self.channels > max_channels:
            raise ValueError(
                f"requested {self.channels} channels but virtual device "
                f"supports {max_channels}"
            )

        sample_rate = self.sample_rate_hz or int(device["default_samplerate"])
        frames = max(1, round(self.duration_seconds * sample_rate))
        samples = sd.rec(
            frames,
            samplerate=sample_rate,
            channels=self.channels,
            dtype="float32",
            device=self.device_index,
            blocking=True,
        )
        return samples, {
            "backend": "macos_virtual_loopback",
            "device_name": device_name,
            "device_index": self.device_index,
            "sample_rate_hz": sample_rate,
            "channels": self.channels,
            "duration_seconds": frames / self.sample_rate_hz,
            "dtype": str(samples.dtype),
            "sample_format": "float32",
        }
