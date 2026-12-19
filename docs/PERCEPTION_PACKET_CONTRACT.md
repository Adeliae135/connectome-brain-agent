# Perception packet contract

## Scope

This change introduces the backend-neutral data contract for sensor observations.
It does not yet implement operating-system capture, pretrained encoders, or
runtime fusion. Those remain subsequent Stage 5 tasks.

## Packet semantics

Every observation is represented by `SensorPacket`:

- `modality`: screen, camera, microphone, or system audio.
- `timestamp_ns`: Unix timestamp in nanoseconds for cross-process correlation.
- `monotonic_ns`: optional local monotonic timestamp for latency measurement;
  never compare it across machines.
- `sequence`: source-local monotonically increasing sequence number.
- `source`: stable device/adapter identity.
- `status`: valid, disabled, unavailable, permission denied, device error, or
  capture error.
- `payload`: modality-specific data. The contract does not force images,
  waveforms, and text into one tensor representation.
- `metadata`: optional shape, dtype, sample-rate, channel, and device details.
- `error`: concise diagnostic information when capture did not succeed.

A valid packet must contain a payload. A non-valid packet must not contain a
payload. In particular, missing data is never represented as a zero tensor.
Consumers must inspect status before using payload.

## Batches and adapters

`SensorBatch` groups packets from one read cycle. Multiple devices may emit
packets for the same modality. `SensorAdapter` defines the synchronous
`read_all() -> SensorBatch` boundary; blocking implementations must be invoked
off an asyncio event loop.

`UnavailableSensorAdapter` is a reference/headless implementation that emits
explicit unavailable packets and monotonically increasing per-modality sequence
numbers. It is not a physical capture implementation.

## Provenance and scientific limits

These contracts describe software observations, not biological sensory
representations. Payload provenance and encoder identity should be recorded in
metadata by concrete adapters. Pretrained encoders, when added, must remain
explicit optional baselines and must not be described as capabilities learned
by the brain-inspired core.

## Next Stage 5 increments

1. Add platform-specific screen, camera, microphone, and loopback capture
   adapters with permission and device error reporting.
2. Add optional vision/audio encoder interfaces and reproducible baseline tests.
3. Integrate batches into the daemon without silently coercing invalid packets
   into zero-valued sensory embeddings.
4. Add cross-platform CI coverage and hardware-optional smoke tests.
