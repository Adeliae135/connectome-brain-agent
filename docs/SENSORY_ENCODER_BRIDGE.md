# Sensory encoder bridge

## Purpose

This bridge adapts the existing batch-oriented self-supervised vision and audio
encoders to the packet-level `SensoryEncoder` protocol used by
`SensoryCortex`. The original model classes and training objectives remain
unchanged.

## Dispatch

- Screen and camera packets use `VisionSensoryEncoderAdapter`.
- Microphone and system-loopback packets use `AudioSensoryEncoderAdapter`.
- `register_existing_sensory_encoders` registers only explicitly supplied
  encoder instances. It does not instantiate random or untrained models.
- Each packet is wrapped in a one-packet `SensorBatch`, preserving its source,
  sequence, and timestamp in the returned `EncodedSensorySignal`.

## Important boundaries

The current vision/audio encoders are self-supervised reconstruction baselines.
Their embeddings are not semantic labels, speech transcripts, object tracks, or
causal explanations. The adapter does not improve their learned representations.

This is an inference bridge, not live device capture or lifecycle integration.
Capture adapters still produce `SensorBatch` objects, and callers must
explicitly invoke `SensoryCortex.process`. The audio adapter consumes one
configured waveform window per packet; chunking, overlap, buffering, and clock
drift correction belong to a later stream scheduler.

A single model instance may be registered for both screen/camera or
microphone/system-audio modalities. This is an engineering convenience, not a
claim that those sensory pathways are biologically identical.
