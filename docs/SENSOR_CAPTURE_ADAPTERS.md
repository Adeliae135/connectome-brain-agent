# Platform multimodal sensor capture

PlatformMultimodalCaptureAdapter implements the repository's SensorBatch /
SensorPacket contract for raw screen, camera, microphone, and system-audio
observations.

## Explicit opt-in

Every capture flag defaults to false. Enabling screen, camera, or microphone
capture is an explicit caller decision. Each capture attempt consumes a
per-modality sequence number and emits a timestamped packet with one of the
contract statuses: valid, disabled, unavailable, permission denied, or capture
error. Failed observations have no payload; they are never represented as zero
embeddings.

Optional libraries are imported only when the matching modality is enabled:

- Screen: mss; raw pixels are normalized to RGB/HWC.
- Camera: OpenCV; the device is released after each capture.
- Microphone: sounddevice; raw float32 samples are returned with the configured
  sample rate.
- System audio: an OS-specific loopback reader must be injected. No generic
  loopback implementation is claimed for Windows or macOS.

## Boundary

This adapter acquires raw observations only. It does not create embeddings,
perform speech recognition, interpret images, or train encoders. A caller must
route valid packets through a versioned SensoryCortex encoder. Permission
errors, unavailable dependencies, and device failures remain explicit in the
packet status and error fields.
