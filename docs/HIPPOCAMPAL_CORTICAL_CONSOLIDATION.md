# Expandable Hippocampal-to-Cortical Associative Memory

## Purpose

This layer transfers replayed hippocampal key/value associations into an
independent cortical slow associative-memory store. It complements, rather
than replaces, the trainable cortical representation transfer in
`evolution/hippocampal_cortical_transfer.py`.

## Runtime flow

1. Awake experience is recorded in the episodic replay buffer.
2. NREM-like replay updates a candidate hippocampal fast-weight state.
3. Each distinct successfully replayed trace becomes a cortical association:
   its sensory/state embedding is the key and the hippocampal readout is the
   associated value.
4. Associations are appended to a dynamically growing slot store. Repeated
   replay of an already consolidated trace does not create duplicate slots.
5. The lifecycle checkpoint serializes keys, values, trace identities and
   provenance. Restore reconstructs the complete associative store.
6. `recall_cortical_associations` performs cosine-similarity retrieval and
   returns a differentiable similarity-weighted value.

## Separation of mechanisms

- Hippocampal fast weights: rapid, mutable within-stream association.
- Cortical representation transfer: gradient-based adjustment of cortical
  model parameters from replay targets.
- Cortical associative store: explicit, expandable key/value memory.

The three mechanisms have different state and update semantics. The
associative store is not yet automatically injected into perception, planning
or language generation; that attention integration is a separate follow-up.

## Capacity and interference

The slot dimension has no configured software cap and no silent eviction.
Actual capacity remains bounded by available memory/storage. Similar or
contradictory keys can interfere during retrieval; top-k retrieval is available
but does not itself solve semantic interference. Retrieval quality, latency,
and memory footprint must be measured as the store grows.

## Scientific scope

The stored values are hippocampal readouts of learned embeddings. This is an
engineering approximation of fast/slow associative memory, not proof of
biological systems consolidation or semantic understanding.
