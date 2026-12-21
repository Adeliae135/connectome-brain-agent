# Expandable Long-Term Memory Storage

## Design

The first implementation provides a persistent, dynamically growing tensor
memory store:

- SQLite stores memory identity, type, timestamp, provenance, metadata, payload
  size and SHA-256 digest.
- Immutable tensor payloads are stored as separate tensor files.
- There is no fixed record count or configured byte quota. Growth is limited by
  the backing filesystem; stats report remaining free capacity.
- Payloads are detached, copied to CPU and written atomically before metadata
  is committed.
- Reads verify SHA-256 by default and use safe tensor-only deserialization.
- Interrupted writes can leave orphan files; reconcile_orphan_payloads removes
  temporary and unreferenced payloads.
- Episodic, semantic and procedural record types share this storage substrate.

## Scope boundary

This is persistent storage, not yet a complete cognitive long-term-memory
system. Semantic graph extraction, approximate nearest-neighbor indexing, RAM
cache management, multimodal object storage, sleep-driven abstraction and
automatic migration from the bounded hippocampal replay buffer remain future
layers.

The store does not silently evict memories. Explicit deletion is available for
future memory-reconstruction and evolution operations. Filesystem exhaustion
surfaces as an I/O error rather than triggering an implicit memory purge.

## Example

    from memory.long_term_memory import LongTermMemory

    memory = LongTermMemory("data/long_term_memory")
    record = memory.store_tensor(
        embedding,
        memory_type="episodic",
        provenance="agent.step",
        metadata={"step": 120, "modality": ["language"]},
    )
    restored = memory.load_tensor(record.memory_id)
    print(memory.stats())
