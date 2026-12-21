# Persistent segmented-event memory

## Scope

This layer persists each completed SegmentedEvent embedding in LongTermMemory
and records its temporal and sensory provenance. It does not turn statistical
change points into semantic event labels.

## Data model

Each episodic long-term-memory record has record_kind=segmented_event and a
versioned metadata envelope containing stable event and episode IDs, start/end
timestamps and duration, observation and visual/audio coverage counts, mean
prediction error, maximum boundary score, source sensory-archive event IDs,
and an optional previous_event_id.

A predecessor pointer is a directed temporal-order relation (follows). It does
not assert semantic similarity, common cause, or causation. Multiple successors
are allowed because the store does not assume a single linear stream.

When a MultimodalSensoryArchive is supplied, source IDs are checked for
existence and matching episode identity. Original bytes remain in that archive;
they are not copied into event memory.

## Retrieval and scaling

iter_events supports episode, time-window, source-event and limit filters. It
sorts by start time, end time and stable event ID. The first implementation
scans episodic metadata and loads embeddings only when requested. An indexed
sequence catalog can be added when profiling shows the scan is a bottleneck.

The underlying LongTermMemory verifies payload digests on load and has no
silent eviction policy.

## Consistency boundary

The embedding and metadata are written through LongTermMemory as one record.
This adapter does not make a distributed transaction with the separate sensory
archive. Source IDs are references, not foreign keys; archived source records
can be explicitly deleted later. Consumers should treat missing source
references as provenance loss, not as a corrupted event embedding.

This is an append-oriented foundation, not yet an automatic live pipeline.
Capture adapters, event segmentation and lifecycle wiring remain separate.
