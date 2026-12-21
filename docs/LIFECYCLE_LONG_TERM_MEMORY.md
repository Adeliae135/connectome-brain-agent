# Lifecycle Integration with Persistent Episodic Memory

The continuous brain lifecycle can receive an optional `LongTermMemory`
instance. When configured, every valid rank-2 experience embedding is persisted
as an episodic tensor record before it is offered to the bounded hippocampal
replay buffer.

Each record includes:

- the detached tensor payload;
- source provenance;
- lifecycle trace ID and step;
- importance, uncertainty and conflict values;
- modality label for the current agent-state embedding.

The replay buffer remains a bounded working set for NREM replay. Eviction from
that buffer does not delete the archived long-term record. This separates
short-horizon replay scheduling from long-horizon experience retention.

The integration is opt-in: callers that do not supply a persistent store retain
the previous in-memory-only behavior. A storage I/O failure is surfaced to the
caller rather than silently dropping the experience or pretending it was
archived.

This step archives agent-state embeddings only. It does not yet persist raw
language, visual or audio observations, automatically reload archived records
into replay, create semantic concepts, or perform ANN retrieval. Those are
separate follow-up milestones.
