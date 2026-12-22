# Autonomous cortical candidate promotion

Hippocampal replay trains an isolated cortical candidate. It does not directly
change the serving cortex. Promotion is a separate autonomous operation and
does not require human approval.

## Promotion conditions

1. A bounded holdout set must be available from traces that have never been
   used to train the current candidate, including prior sleep cycles.
2. Holdout provenance must be disjoint from the candidate's persisted lifetime
   replay-training provenance.
3. Live and candidate cortex must have identical state schemas and independent
   module storage.
4. Candidate and live outputs are evaluated with the same stateless cortical
   representation adapter. Both losses and all evaluated tensors must be finite.
5. An independent state-integrity pass validates architecture, dtype, shape,
   finite values, and a SHA-256 digest before and after evaluation.
6. Candidate holdout MSE must not regress relative to the live cortex.
7. A bounded, digest-verified copy of the pre-promotion live state is retained
   before the candidate state is applied. The live state is verified again
   after the write; any failed write triggers immediate rollback.

If no disjoint holdout is available, or the candidate regresses, the candidate
remains isolated and the serving cortex is unchanged. This is an abstention,
not a training failure. A later sleep cycle can evaluate the accumulated
candidate against a new disjoint holdout.

## Recovery

The lifecycle checkpoint stores the last pre-promotion cortical state and its
digest. After restoring a lifecycle checkpoint, the runtime can call
`restore_cortical_live_recovery()` to restore that verified state. The
recovery point is separate from the candidate and the live serving parameters.

## Scientific scope

This is an engineering approximation of offline replay-based systems
consolidation. It does not establish biological equivalence to hippocampal-
neocortical consolidation or guarantee semantic generalization. The disjoint
holdout is an operational safeguard against replay-set overfitting, not a
complete measure of cortical competence.

A structural topology change invalidates the old candidate lineage and its
parameter-only recovery point. The lifecycle discards that stale candidate,
starts a new candidate from the new live architecture, and clears the
incompatible recovery point. Promotion is attempted only after the sleep
cycle's structural evolution has completed, so a new recovery point matches
the serving cortex topology.
