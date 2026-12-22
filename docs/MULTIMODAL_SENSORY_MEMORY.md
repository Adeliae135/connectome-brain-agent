# Multimodal Sensory Memory Foundation

## Purpose

The sensory archive preserves original visual, audio, text and action payloads
independently of learned tensor representations. This is important because
future encoders may change: the original observations can be decoded and
re-encoded without treating an old embedding as the only surviving evidence.

The implementation is an archive and association substrate. It is not a
camera/microphone capture system, media decoder, trained encoder, automatic
event segmenter, clock synchronizer, or semantic understanding model.

## Storage split

- `MultimodalSensoryArchive`: opaque original payload bytes plus event metadata
  and integrity digests, stored as immutable payload files with SQLite indexes.
- `LongTermMemory`: tensor representations and learned feature payloads.
- `HippocampalEpisodicReplayBuffer`: bounded active replay working set.
- `CortexState` and cortical transfer: current learned representations.

The sensory archive has no configured record-count or byte quota. Filesystem
capacity is the physical limit. It does not silently evict old observations.
Deletion is explicit through `delete_event`.

## Event contract

Every archived segment has:

- stable event and episode IDs;
- modality (`vision`, `audio`, `text`, `action`, or `other`);
- timestamp and duration in nanoseconds;
- media type;
- JSON-compatible provenance/decoder metadata;
- byte length and SHA-256 digest.

The timestamp is supplied by the capture adapter. Adapters that need
cross-device alignment must map their clocks into a shared time domain before
writing events and should preserve original clock details in metadata. The
archive does not infer clock offsets or interpolate missing samples.

An episode groups observations that belong to one experience. Events can be
queried by episode, modality and time range with stable pagination. Payloads
are loaded separately so listing a large archive does not load media bytes into
RAM.

The sensory stream persists the original `SensorModality` value in
`metadata.sensor_modality`, in addition to the archive's coarser modality
index. This distinction is required to reconstruct screen versus camera and
microphone versus system-audio packets.

## Cross-modal associations

`associate_events` stores a directed, typed relationship between two existing
events, for example `same_observed_event`, `audio_describes_visual`, or
`temporally_precedes`. These links are explicit inputs from an alignment or
event-understanding component; this archive does not infer semantic
correspondence automatically.

Associations are indexed by event identity and are removed if either event is
explicitly deleted. Original payload integrity is checked on read.

## Archive replay into current encoders

`SensoryArchiveReplayAdapter` provides a bounded bridge from archived events
back into the current `SensoryCortex`:

1. Query one stable page by episode, archive modality and/or time range.
2. Verify each payload's SHA-256 digest while loading it.
3. Resolve the original sensor modality, source, sequence and timestamp from
   event provenance.
4. Invoke an explicitly supplied decoder for that modality to turn opaque
   bytes into the native payload expected by its encoder.
5. Reconstruct `SensorPacket` objects and dispatch them through the active
   `SensoryCortex` encoders.
6. Return event-ID-to-signal associations so replayed features remain traceable
   to their original archived observations.

Decoders are caller-owned and mandatory per replayed modality. The adapter
never guesses codecs, uses unsafe implicit deserialization, or silently
substitutes raw bytes for image/audio arrays. Missing or contradictory
provenance fails closed. Unsupported modalities remain explicit in the
`SensoryCortexBatch`.

This is an encoder replay bridge, not yet an archive-to-hippocampus replay or
sleep-consolidation integration. It does not mutate lifecycle state, long-term
memory, or the active episodic replay buffer.

## Intended broader flow

1. Platform adapters capture image/video and audio segments.
2. Adapters normalize timestamps and attach capture provenance.
3. Sensory archive persists original bytes and event metadata.
4. Modality-specific decoders restore native inputs; current encoders produce
   new representations linked to source event IDs.
5. Temporal segmentation and cross-modal association connect events into
   episodes.
6. A separately designed replay/consolidation component may sample bounded
   event/feature windows and decide how to update hippocampal or cortical
   memory.
7. Re-encoding and consolidation can evolve representations while retaining
   original sensory evidence.

## Current limitations

- No OS capture adapters are connected to this archive yet.
- Video/audio payload codecs, chunking and serialization remain caller-owned;
  the replay adapter requires explicit decoder callbacks.
- No automatic event segmentation, clock drift correction or multimodal
  semantic fusion.
- No archive-to-hippocampus replay, ANN index, semantic graph, or sleep replay
  integration.
- No compression, deduplication or retention policy; disk capacity remains the
  practical bound.


## Explicit sensory-to-hippocampal replay ingestion

`perception.sensory_hippocampal_replay.SensoryHippocampalReplayBridge`
is a separate, opt-in bridge from a bounded
`SensoryArchiveReplayResult` page to detached `EpisodicTensorTrace`
candidates. It does not call `SensoryAgentCoordinator.step()`, the live agent,
or a lifecycle/sleep method.

The caller supplies a pure, versioned trace encoder. It receives the encoded
signals for one deterministic timestamp window and must return a finite
floating-point tensor with the explicitly configured `[batch_size, hidden_dim]`
shape. `hidden_dim` must match the target `HippocampalFastMemory.hidden_dim`,
and `batch_size` must match the replay state batch. The window is explicitly
defined by `timestamp_ns // window_ns`; modality-aware projection and temporal
aggregation are the encoder's responsibility. The bridge preserves a
structured provenance record containing episode ID, every archive event ID,
original modality/source/sequence/timestamp, sensory encoder ID/version, and
aggregator ID/version. A window cannot mix versions of the same modality.

Candidate construction has no persistence or replay-buffer side effects.
The separate `commit()` operation validates the batch, persists each trace
to `LongTermMemory`, then applies the complete batch to the bounded
`HippocampalEpisodicReplayBuffer`. Deterministic trace IDs make identical LTM
writes idempotent. A partial LTM failure reports already-persisted IDs and
leaves the active buffer unchanged; retrying the same candidates safely
reuses those records. If buffer insertion fails after persistence, retry the
same candidates. After a process restart, `recover_persisted()` rebuilds
candidates from durable LTM records, verifies their provenance and tensor
payloads, and retries buffer insertion. The buffer reports deterministic
capacity evictions.

Aggregator ID/version is a compatibility boundary: traces produced by
different aggregator versions cannot share one active buffer. Unversioned
legacy traces also cannot be mixed with imported sensory traces. Existing
NREM replay continues through the established
`HippocampalReplayRunner` / `HippocampalEpisodicReplayBuffer.replay()`
path; the bridge does not create a second sleep policy.

The bridge never guesses codecs, deserializes raw payloads, interprets event
semantics, updates cortical weights, or performs live inference. Encoder
purity and projection quality remain caller-owned contracts.
