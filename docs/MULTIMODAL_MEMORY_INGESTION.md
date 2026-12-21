# Multimodal Memory Ingestion

## Purpose

`MultimodalMemoryIngestor` connects existing timestamped perception packets,
the raw sensory archive, modality-specific encoders and tensor long-term memory.
It consumes a completed `SensorWindow`; it does not own hardware capture or
clock synchronization.

## Ingestion sequence

1. Receive a `SensorWindow` whose timestamps have already been normalized by
   `TimestampedSensorWindowAssembler`.
2. For every VALID packet, serialize the original payload and persist it in
   `MultimodalSensoryArchive` before feature extraction.
3. Encode each packet independently with the configured visual or audio
   encoder. Per-packet encoding avoids losing earlier frames/audio chunks to
   the existing convenience encoders' latest-packet selection behavior.
4. Persist finite embeddings in `LongTermMemory` with episode ID, source event
   ID, source modality, corrected timestamp and encoder version.
5. Create typed `temporally_coincident` associations for vision/audio events
   whose corrected timestamps are within the configured association window.

Invalid packets are not archived or encoded; their count is reported.
Unconfigured encoders do not prevent raw sensory preservation. Encoding and
storage errors are surfaced to the caller rather than silently dropping data.

## Raw payload representation

- bytes and bytearray are preserved as opaque bytes.
- NumPy arrays are stored as contiguous raw bytes with dtype and shape metadata.
- Torch tensors are copied to CPU and stored as contiguous raw bytes with dtype
  and shape metadata. bfloat16 is represented through its uint16 bit pattern.
- Object-dtype NumPy arrays and unsupported payload objects are rejected.

The archive metadata retains the sensor modality/source/sequence, original and
corrected timestamps, applied clock offset, payload encoding and capture
metadata. The stored media type is a generic raw-array type unless the capture
adapter supplies an explicit media type. This is not a codec/container format:
decoding uses the recorded dtype, shape, channel/sample metadata and caller's
media-specific decoder.

## Encoder behavior and scientific boundary

The ingestor accepts the existing trainable `VisionSensorEncoder` and
`AudioSensorEncoder`. It does not load pretrained weights or train either
encoder. A newly initialized encoder can produce embeddings, but those vectors
must not be interpreted as semantic understanding. Encoder version strings
are caller-supplied and default to `unspecified`.

Raw observations and learned embeddings are stored separately. Future encoder
architectures can reprocess archived observations without treating old
embeddings as the only remaining evidence.

## Temporal association boundary

Association uses corrected wall-clock timestamps already present in the
window. It is a coarse temporal-coincidence relation, not proof that a sound
caused or semantically describes a visual event. Better alignment will require
capture-clock calibration, drift estimation, event segmentation and learned
cross-modal correspondence.

## Limits

- The caller must create and supply the aligned `SensorWindow`.
- Duplicate identity tracking in the streaming window assembler is bounded by `max_seen_identities` (default 100,000). A packet identity older than this recent-history horizon may be accepted again; durable archive event IDs remain independent.
- Capture adapters are not automatically wired into this ingestor.
- Only visual and audio feature encoders are currently supported.
- The current encoder APIs use one observation per call; batching and throughput
  optimization are future work.
- The archive and tensor store are separate transactions. A failure after raw
  archival can leave a valid raw event without a feature record; this preserves
  evidence and can be retried/re-encoded later.
