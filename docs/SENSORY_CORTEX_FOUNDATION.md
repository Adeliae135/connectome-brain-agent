# Sensory Cortex foundation

## Purpose

The Sensory Cortex is a modality-neutral dispatch boundary between timestamped
sensor packets and independently implemented modality encoders. It extends the
existing SensorPacket/SensorBatch contracts rather than replacing them.

## Data path

1. A platform or domain adapter emits SensorPacket objects in SensorBatch.
2. Timestamp alignment remains the responsibility of
   TimestampedSensorWindowAssembler.
3. SensoryCortex dispatches each valid packet only to the encoder registered
   for that exact modality.
4. Encoders return EncodedSensorySignal with source identity, timestamp,
   encoder ID/version, representation, quality estimate, and optional spatial
   frame/unit metadata.
5. Unsupported modalities and invalid/unavailable packets are returned in
   separate collections. No zero vectors or synthetic sensory data are made.

## Extensible modalities

The modality vocabulary includes screen, camera, microphone, system audio,
text, touch, smell, taste, proprioception, interoception, spatial, temporal,
system telemetry, and action. Adding a modality name does not mean a capture
adapter, encoder, or biological sensor model exists for it.

System telemetry is an internal software-state signal, not a claim that the
agent has human physiological interoception. Spatial/temporal/action signals
are derived domains unless a concrete sensor adapter establishes otherwise.

## Encoder contract

EncoderDescriptor versions the modality, encoder identity, output dimension,
representation kind, normalization declaration, temporal stride, and optional
coordinate frame/unit. EncodedSensorySignal preserves the originating source,
sequence, and timestamp. The dispatcher rejects provenance mismatches.

Quality, confidence, and uncertainty are explicit [0, 1] estimates. They are
not automatically calibrated probabilities; calibration must be measured per
encoder and dataset.

SpatialReference requires named axes, a frame identifier, and a unit. The
system never silently assumes meters, world coordinates, or handedness.

## Efficiency and scope

Dispatch is event-driven and processes only packets in the submitted batch.
It does not poll devices, keep an unbounded queue, or re-encode old packets.
Capture scheduling, bounded queues/backpressure, adaptive sampling, temporal
fusion, prediction-error gating, and live lifecycle integration remain future
runtime work.

Existing vision/audio encoders currently consume SensorBatch rather than the
packet-level SensoryEncoder protocol. They are not silently wrapped or claimed
to be connected by this foundation. A subsequent integration should add
explicit adapters that preserve their model versions and source provenance.

This is an engineering interface foundation, not a biologically validated
sensory cortex model or evidence of semantic perception.
