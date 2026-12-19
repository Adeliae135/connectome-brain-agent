# System audio loopback backends

## Scope

The system-audio modality is distinct from microphone input. These backends
capture audio rendered by the computer or explicitly routed to a virtual
loopback device. They never silently substitute a microphone.

Both classes are synchronous callables and can be supplied to
`PlatformSensorAdapter.default(system_audio_capture=...)`. Run capture in a
worker thread because device reads block.

## Windows: WASAPI loopback

Install the optional dependency:

```powershell
python -m pip install PyAudioWPatch
```

Example:

```python
from perception.platform_adapters import PlatformSensorAdapter
from perception.system_audio import WindowsWasapiLoopbackCapture

adapter = PlatformSensorAdapter.default(
    system_audio_capture=WindowsWasapiLoopbackCapture(
        duration_seconds=0.1,
        channels=2,
    )
)
batch = adapter.read_all()
```

The default WASAPI render endpoint's loopback device is selected by
PyAudioWPatch. An explicit device index is accepted only when the device
reports itself as a loopback device. The backend returns normalized float32
PCM samples with shape `(frames, channels)`.

## macOS: virtual audio routing

macOS does not expose a universally available, permission-free system-output
input device through PortAudio. This backend therefore requires a separately
installed virtual audio driver such as BlackHole.

1. Install BlackHole using its official distribution instructions.
2. Configure macOS Sound settings or Audio MIDI Setup to route system output
   to BlackHole (or a Multi-Output Device that includes it).
3. Find the BlackHole input device index using `sounddevice.query_devices()`.
4. Pass that index to `MacOSVirtualLoopbackCapture`. The default name guard
   requires the selected device name to contain `BlackHole`; change
   `expected_device_name` only when intentionally using another virtual
   loopback driver.

Install the optional Python dependency:

```bash
python -m pip install sounddevice
```

Example:

```python
from perception.platform_adapters import PlatformSensorAdapter
from perception.system_audio import MacOSVirtualLoopbackCapture

adapter = PlatformSensorAdapter.default(
    system_audio_capture=MacOSVirtualLoopbackCapture(
        device_index=4,  # Replace with the locally discovered BlackHole input index.
        duration_seconds=0.1,
        # Defaults to the virtual device's configured sample rate.
        channels=2,
    )
)
batch = adapter.read_all()
```

The explicit device-name check is intentional: accidentally capturing a
physical microphone must not be mislabeled as system audio. The user must
configure audio routing and grant any OS permissions requested by the driver.

## Status and limitations

- Missing optional packages are surfaced by `PlatformSensorAdapter` as a
  capture failure with the dependency error; they are not replaced by silence.
- Missing devices, permission failures, and runtime capture errors are
  preserved by the common packet status contract.
- Windows support uses WASAPI loopback through PyAudioWPatch, not microphone
  capture.
- macOS support uses an explicitly configured virtual input driver. This is
  not a native ScreenCaptureKit implementation and does not configure routing
  automatically.
- Linux has no backend in this change.
- Hardware access is not required for unit tests; fake host APIs are used.
