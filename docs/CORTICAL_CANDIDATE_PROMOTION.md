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

## Longitudinal evaluation and adaptive promotion

Each completed independent comparison records the baseline loss, candidate
loss, relative improvement, required improvement margin, holdout size,
provenance, and promotion outcome. The history is bounded (128 observations
by default) and is included in lifecycle checkpoints.

The minimum gain margin adapts to recent outcome variability using a robust
median-absolute-deviation estimate of the rolling relative-improvement
history. With fewer than three observations, the additional margin is zero.
As observed variability rises, the required improvement rises, capped at 2%
by default. The configured non-regression limit remains an independent hard
constraint; adaptation can never override it or authorize a candidate that
exceeds the allowed regression.

This is a conservative engineering heuristic, not a calibrated statistical
confidence interval. The history makes promotion decisions auditable and
allows the threshold to respond to observed instability without changing
the safety policy or introducing human approval.


## Longitudinal quality and evaluation-cost metrics

The lifecycle exposes `cortical_promotion_metrics`, backed by the same
bounded, checkpointed promotion history. It reports observation and promotion
counts/rate, median relative improvement, median baseline/candidate loss,
total holdout examples, and total/median wall-clock time spent on the paired
baseline/candidate evaluation and integrity checks.

Each observation stores a holdout evaluation signature. The signature
includes tensor schema and coarse (two-decimal) embedding/target mean and
standard-deviation summaries. Adaptive-margin history is consulted only when
the current holdout matches the same signature bucket; observations from a
different shape, dtype, or coarse distribution bucket cannot silently tune
the current threshold. This is a coarse compatibility guard, not a formal
distribution-shift test or statistical confidence interval.

Evaluation time is measured with a monotonic wall clock around the paired
evaluation and integrity checks. It is not an operation count, energy estimate,
or hardware-independent compute metric. Compare timing only within a stable
device/runtime environment. Promotion history and these aggregates survive
lifecycle checkpoint round trips.
