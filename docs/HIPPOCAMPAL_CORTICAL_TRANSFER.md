# Hippocampal-to-cortical representation transfer

`evolution/hippocampal_cortical_transfer.py` provides a replay-based
representation-distillation path from hippocampal retrieval targets into an
isolated cortical candidate.

## Data flow

1. The lifecycle records awake experience as detached episodic embeddings.
2. NREM replay updates the hippocampal fast-weight state.
3. The lifecycle selects traces actually replayed and snapshots their
   hippocampal retrievals as detached teacher targets.
4. `CorticalRepresentationEncoder` runs a cortical module from a fresh
   zeroed runtime state for each training batch.
5. `HippocampalCorticalTransferRunner` trains only an isolated candidate and
   reports measured loss, optimizer steps, and example provenance.
6. The candidate is retained by the lifecycle and included in lifecycle
   checkpoints. The live serving cortex is not modified by this transfer path.

## Integrity boundary

- The candidate is a deep copy of the live cortex. Runtime checks reject
  shared module instances, parameter storage, and buffer storage.
- Optimizer parameter references must be non-empty and belong exclusively to
  the candidate. Live model parameters cannot be updated by the transfer
  optimizer.
- Operation provenance is required independently of per-example provenance.
- Replay count, tensor payload size, candidate parameter count, and epoch count
  have explicit configurable upper bounds.
- Candidate parameters, buffers, gradients, and optimizer state are checked
  for finite values. A pre-update snapshot covers candidate parameters,
  buffers, gradients, and optimizer state; any exception restores that state.
- Candidate state is checkpointed and restored against the current cortical
  architecture. A mismatched architecture or non-finite candidate state is
  rejected.
- Candidate learning does not itself promote or replace the live cortex.
  Promotion remains a separate operation and must require isolated evaluation,
  independent integrity validation, a recoverable live checkpoint, and
  resource bounds. No human approval gate is required.

## Scientific limitations

- The target is a hippocampal retrieval, not a guaranteed semantic label.
- This is an engineering distillation approximation, not a validated biological
  systems-consolidation mechanism.
- No quality floor or regression rejection is applied during candidate
  learning; finite candidate updates may increase loss. Promotion must evaluate
  the candidate independently before replacing serving state.
- The transfer does not yet implement semantic abstraction, temporal sequence
  reconstruction, or automatic language/vision/audio experience capture.
