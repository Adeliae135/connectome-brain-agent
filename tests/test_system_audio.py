"""Hardware-independent tests for optional system-audio backends."""
from __future__ import annotations

import sys
import types
import unittest
from unittest.mock import patch

import numpy as np

from perception.system_audio import (
    MacOSVirtualLoopbackCapture,
    WindowsWasapiLoopbackCapture,
)


class _FakeStream:
    def __init__(self, raw: bytes) -> None:
        self.raw = raw
        self.stopped = False
        self.closed = False

    def read(self, frames: int, exception_on_overflow: bool = False) -> bytes:
        return self.raw

    def stop_stream(self) -> None:
        self.stopped = True

    def close(self) -> None:
        self.closed = True


class _FakePyAudio:
    def __init__(self, device: dict, raw: bytes) -> None:
        self.device = device
        self.stream = _FakeStream(raw)
        self.terminated = False
        self.open_args = None

    def get_default_wasapi_loopback(self) -> dict:
        return self.device

    def get_device_info_by_index(self, index: int) -> dict:
        return {**self.device, "index": index}

    def open(self, **kwargs):
        self.open_args = kwargs
        return self.stream

    def terminate(self) -> None:
        self.terminated = True


class WindowsLoopbackTests(unittest.TestCase):
    def test_captures_default_wasapi_loopback(self) -> None:
        raw = np.array([0, 16384, -16384, 32767], dtype=np.int16).tobytes()
        audio = _FakePyAudio(
            {"index": 7, "name": "Speakers (loopback)", "maxInputChannels": 2,
             "defaultSampleRate": 16000},
            raw,
        )
        fake_module = types.SimpleNamespace(
            PyAudio=lambda: audio,
            paInt16=8,
        )
        with patch("perception.system_audio.platform.system", return_value="Windows"), patch.dict(
            sys.modules, {"pyaudiowpatch": fake_module}
        ):
            samples, metadata = WindowsWasapiLoopbackCapture(
                duration_seconds=0.000125, channels=2
            )()

        self.assertEqual(samples.shape, (2, 2))
        self.assertEqual(samples.dtype, np.float32)
        self.assertEqual(metadata["backend"], "windows_wasapi_loopback")
        self.assertEqual(metadata["device_index"], 7)
        self.assertTrue(audio.stream.stopped)
        self.assertTrue(audio.stream.closed)
        self.assertTrue(audio.terminated)

    def test_rejects_non_loopback_device(self) -> None:
        audio = _FakePyAudio(
            {"index": 3, "name": "Microphone", "maxInputChannels": 2,
             "defaultSampleRate": 16000, "isLoopbackDevice": False},
            b"",
        )
        fake_module = types.SimpleNamespace(PyAudio=lambda: audio, paInt16=8)
        with patch("perception.system_audio.platform.system", return_value="Windows"), patch.dict(
            sys.modules, {"pyaudiowpatch": fake_module}
        ):
            with self.assertRaisesRegex(ValueError, "WASAPI loopback"):
                WindowsWasapiLoopbackCapture(device_index=3)()
        self.assertTrue(audio.terminated)

    def test_rejects_wrong_host(self) -> None:
        with patch("perception.system_audio.platform.system", return_value="Linux"):
            with self.assertRaisesRegex(RuntimeError, "only on Windows"):
                WindowsWasapiLoopbackCapture()()


class MacOSLoopbackTests(unittest.TestCase):
    def test_captures_explicit_virtual_device(self) -> None:
        fake_sd = types.SimpleNamespace(
            query_devices=lambda index, kind: {
                "name": "BlackHole 2ch", "max_input_channels": 2
            },
            rec=lambda frames, **kwargs: np.ones((frames, kwargs["channels"]), dtype=np.float32),
        )
        with patch("perception.system_audio.platform.system", return_value="Darwin"), patch.dict(
            sys.modules, {"sounddevice": fake_sd}
        ):
            samples, metadata = MacOSVirtualLoopbackCapture(
                device_index=4, duration_seconds=0.001, sample_rate_hz=1000
            )()

        self.assertEqual(samples.shape, (1, 2))
        self.assertEqual(metadata["device_name"], "BlackHole 2ch")
        self.assertEqual(metadata["backend"], "macos_virtual_loopback")


    def test_uses_virtual_device_default_sample_rate(self) -> None:
        fake_sd = types.SimpleNamespace(
            query_devices=lambda index, kind: {
                "name": "BlackHole 2ch",
                "max_input_channels": 2,
                "default_samplerate": 48000,
            },
            rec=lambda frames, **kwargs: np.zeros(
                (frames, kwargs["channels"]), dtype=np.float32
            ),
        )
        with patch("perception.system_audio.platform.system", return_value="Darwin"), patch.dict(
            sys.modules, {"sounddevice": fake_sd}
        ):
            samples, metadata = MacOSVirtualLoopbackCapture(
                device_index=4, duration_seconds=0.001
            )()

        self.assertEqual(samples.shape, (48, 2))
        self.assertEqual(metadata["sample_rate_hz"], 48000)
        self.assertAlmostEqual(metadata["duration_seconds"], 0.001)

    def test_refuses_non_virtual_input_device(self) -> None:
        fake_sd = types.SimpleNamespace(
            query_devices=lambda index, kind: {
                "name": "Built-in Microphone", "max_input_channels": 2
            },
            rec=lambda *args, **kwargs: self.fail("capture must not start"),
        )
        with patch("perception.system_audio.platform.system", return_value="Darwin"), patch.dict(
            sys.modules, {"sounddevice": fake_sd}
        ):
            with self.assertRaisesRegex(ValueError, "expected virtual-device name"):
                MacOSVirtualLoopbackCapture(device_index=1)()

    def test_rejects_wrong_host(self) -> None:
        with patch("perception.system_audio.platform.system", return_value="Windows"):
            with self.assertRaisesRegex(RuntimeError, "macOS only"):
                MacOSVirtualLoopbackCapture(device_index=0)()


if __name__ == "__main__":
    unittest.main()
