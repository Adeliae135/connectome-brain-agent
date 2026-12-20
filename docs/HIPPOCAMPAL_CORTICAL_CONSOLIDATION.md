# Hippocampal-to-Cortical Associative Consolidation

## Purpose

This module adds a sleep-dependent transfer path from replayed hippocampal
fast-weight associations into a separate cortical slow associative-memory
state. It is an explicit engineering approximation of complementary
fast/slow memory systems, not a biological reconstruction.

## Data flow

1. Awake runtime steps record detached episodic input embeddings.
2. During configured NREM-like stages, the hippocampal replay buffer replays
   selected traces into a candidate HippocampalMemoryState.
3. HippocampalCorticalConsolidator reads the replayed association from the
   candidate hippocampal state.
4. The original trace embedding is used as the cortical retrieval key and the
   hippocampal readout as its associated value.
5. A bounded learning-rate update is applied to a candidate
   CorticalAssociativeMemoryState.
6. The lifecycle runtime retains this slow state and includes it in lifecycle
   checkpoints. recall_cortical_memory() exposes explicit associative recall.

## Stability and provenance

- Transfer is limited to traces successfully replayed in the current NREM-like
  stage; skipped or malformed batch shapes are reported.
- Transfer strength is gated by importance, recency and conflict.
- Repeated replay has diminishing transfer strength based on the per-stream
  consolidation count.
- Slow weights are bounded by a configurable absolute limit.
- The input hippocampal and cortical states and hippocampal module parameters
  are not mutated; the result is returned as a candidate state.
- The runtime stores the cortical state separately from CortexState to avoid
  silently changing existing model-call and session-state contracts.

## Scientific limitations

The current trace is a vector embedding, not a structured episode with
entities, relations, temporal roles or grounded semantic labels. The transferred
association is therefore a key/value relation in embedding space. It does not
establish concept formation, language-level semantic understanding, or
hippocampal replay fidelity to biological sleep.

The current recall API is explicit and is not yet automatically injected into
the agent's perception, planning or language-generation path. A later integration
must define a stable memory query representation, retrieval gating, confidence,
source attribution and interference evaluation before it can influence actions.

## Evaluation targets

Future benchmarks should measure:
- delayed associative recall after the hippocampal fast state is reset;
- retention across multiple sleep cycles;
- interference when similar keys map to different values;
- transfer selectivity under low importance or high conflict;
- generalization to held-out paraphrases/representations once semantic encoders
  exist;
- retrieval latency and memory footprint as the slow store grows.

Compare against no-consolidation, direct-fast-memory-only and naive replay
baselines. Report retention and interference together; do not optimize recall
accuracy while ignoring catastrophic interference.
