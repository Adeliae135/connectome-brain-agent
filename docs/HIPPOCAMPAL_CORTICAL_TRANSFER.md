# Hippocampal-to-cortical representation transfer

`evolution/hippocampal_cortical_transfer.py` adds an explicit replay-based
distillation path from hippocampal fast memory into trainable cortical
parameters.

## Data flow

1. The caller selects an episodic embedding and the current hippocampal memory
   state.
2. `CorticalTransferExample.from_hippocampus(...)` snapshots the hippocampal
   retrieval as a detached teacher target.
3. The caller batches examples and invokes
   `HippocampalCorticalTransferRunner.consolidate` with a trainable encoder and
   its optimizer.
4. The encoder is trained to reproduce the stored representations. Loss before
   and after training, update count, and provenance are returned.

`CorticalRepresentationEncoder` adapts `HemisphericDualCortex` to the
representation-encoder interface using a fresh zeroed runtime state per batch.
This makes the transfer update cortical module parameters rather than the
hippocampal fast-weight state.

## Important boundaries

- The target is a hippocampal retrieval, not a guaranteed semantic label.
- Callers must choose which memories to replay and provide genuine optimizer
  ownership for the cortical parameters.
- The runner does not automatically schedule itself from sleep stages or
  mutate the serving model; callers should train an isolated candidate and
  decide when to install/checkpoint it.
- No retention, generalization, or biological-fidelity claim is implied.
- There is no quality gate: loss is observational and regressions are retained
  as experimental outcomes.
