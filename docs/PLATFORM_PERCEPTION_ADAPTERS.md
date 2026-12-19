# Platform perception adapters

## Implemented capture paths

PlatformSensorAdapter.default() lazily configures desktop screen capture through MSS, camera capture through OpenCV, and microphone capture through sounddevice. It also accepts an explicitly supplied system-audio loopback backend.

The adapter emits one packet per modality per read cycle. Missing backends produce UNAVAILABLE packets; permission failures produce PERMISSION_DENIED; other device/capture failures produce CAPTURE_ERROR. No failure is converted to a valid zero-valued tensor.

Capture dependencies are imported lazily. Headless environments can import the package without initializing hardware. Capture is synchronous and may block; invoke read_all in a worker thread.

## Platform limitations

MSS, OpenCV, and sounddevice rely on host-specific permissions, drivers, and device configuration. This is a portable integration layer, not a guarantee that hardware is available on every OS. System loopback is not inferred from microphone input. A genuine Windows WASAPI loopback or macOS virtual/approved audio-routing backend must be supplied as system_audio_capture. macOS screen and microphone permissions must be granted by the user.

## Payload conventions

Screen and camera frames are NumPy arrays in BGR channel order. Microphone payloads are float32 NumPy arrays with explicit sample rate and channel metadata. Encoders remain a separate optional stage and must not be confused with raw sensor acquisition.
