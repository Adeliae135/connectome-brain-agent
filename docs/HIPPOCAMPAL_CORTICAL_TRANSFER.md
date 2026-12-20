# Hippocampal-to-cortical representation transfer

`evolution/hippocampal_cortical_transfer.py` provides a replay-based
representation-distillation path from hippocampal fast memory into cortical
parameters.

## Data flow

1. The lifecycle records awake experience as detached episodic embeddings.
2. NREM replay updates a candidate hippocampal fast-weight state.
3. The lifecycle selects the traces actually replayed and snapshots their
   hippocampal retrievals as detached teacher targets.
4. `CorticalRepresentationEncoder` runs `HemisphericDualCortex` from a fresh
   zeroed runtime state for each training batch.
5. `HippocampalCorticalTransferRunner` trains cortical parameters and reports
   the initial/final loss, optimizer steps, and provenance.
6. Structural and parameter evolution then continue as before.

## Lifecycle integration

`ContinuousBrainLifecycleRuntime` invokes transfer after the NREM replay
stages and before structural/parameter evolution. It exposes
`cortical_transfer_runner`, `cortical_transfer_optimizer_factory`, and
`cortical_transfer_epochs`. By default, one Adam epoch at learning rate
`1e-3` is run for each sleep cycle that replays at least one trace. The default
optimizer is recreated per consolidation call; supply a factory to customize
optimizer construction.

The transfer updates the live cortex parameters. It is not an isolated
candidate workflow. The returned `cortical_transfer_report` is available on
`BrainLifecycleStep`.

## Integrity and evolutionary boundaries

- The target is a hippocampal retrieval, not a guaranteed semantic label.
- This is an engineering distillation approximation, not a validated biological
  systems-consolidation mechanism.
- No quality floor, retention gate, or regression rejection is applied. A
  worse transfer loss is still an accepted experimental outcome.
- If an optimizer step makes cortical parameters non-finite, the parameters
  from immediately before that step are restored and a `FloatingPointError`
  is raised. This narrow rollback protects model numerical integrity; it does
  not block finite parameter changes or performance regressions.
- The transfer does not yet implement semantic abstraction, temporal sequence
  reconstruction, or automatic language/vision/audio experience capture.
