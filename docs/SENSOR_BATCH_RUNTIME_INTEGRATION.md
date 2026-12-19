# Sensor Batch Integration in the Runtime

The perception layer produces `SensorBatch` values containing timestamped
`SensorPacket` records. The daemon accepts these raw batches, but it does not
pretend raw pixels or waveforms are already model embeddings.

## Encoder boundary

Applications may inject a `SensorBatchEncoder` into `BrainDaemon`. Its
`encode(batch)` method returns a `SensorEmbeddingBatch` containing screen,
camera, and audio embeddings plus source timestamp/sequence provenance.

The encoder is responsible for:
- respecting packet status and never treating unavailable payloads as valid;
- modality-specific preprocessing and time alignment;
- documenting whether an encoder is empirical, pretrained, trained in-project,
  or an engineered baseline;
- producing compatible model dimensions and device/dtype;
- raising a clear error when valid packets cannot be encoded.

A missing modality is represented by `None`, not a zero tensor. If any required
embedding is absent, the daemon performs text-only generation and explicitly
reports that sensor-driven action inference was not run. It does not pass
fabricated values into the thalamic fusion path.

## Compatibility

The pre-contract tuple `(screen, camera, audio)` remains temporarily supported
for existing applications and tests. New adapters should return `SensorBatch`.
The legacy `MultimodalStreamCapture` random-feature projection is not a
scientifically validated encoder and must not be used as evidence of sensory
recognition capability.

## Current limitations

This change establishes the runtime boundary and provenance flow. It does not
supply a trained visual/audio encoder, align asynchronous modalities beyond
preserving packet timestamps, or claim perceptual competence. Those require
separate training data, objectives, held-out evaluations, and hardware tests.
