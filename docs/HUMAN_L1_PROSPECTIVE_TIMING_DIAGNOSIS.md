# Frozen diagnosis of disclosed human L1 timing failures

The [prospective inward-current result](HUMAN_L1_PROSPECTIVE_METADATA.md)
improved equal-cell mean voltage and count errors but all eight spiking
heldout sweeps failed the event-timing criterion. A first-spike count can
be correct while timing is wrong (one 60 pA case had a 100.68 ms first
event error). To distinguish onset, sustained firing and recovery errors,
replay the four already evaluated files (169,422,091 bytes) and eleven
disclosed heldout sweeps, not a fresh generalization experiment.

The immutable diagnostic pins preserve source asset IDs, sizes,
SHA-256, trained passive and two active parameter vectors, original
positive-level splits and every per-sweep comparison from #344 aggregate
artifact 17684210721. Its report SHA-256 is recorded. Reacquire only
the four verified raw files from the exact release; verify byte/hash
again before opening. Use unchanged prospective QC and accepted
observations; require original grouped preflight, sweep inventory
and reference counts, latency, F1, voltage RMSE and coverage to reproduce
within 1e-8 numerical tolerance. No optimizer; no refit of passive or
active parameters.

Report signed first-event errors, chronological one-to-one matches
within the original 5 ms event window, misses/extras, and matched timing
residuals. Describe inter-spike interval distributions and first/last-half
medians (absent when not estimable), plus fixed 250 ms bin counts to
separate onset and sustained firing. Compare signed voltage residuals
using the identical *observed-only* mask for both fits: before first
observed event, within 2–10 ms after observed events, and other
non-event samples. For a silent sweep the full observed-only region
is the before-first region. A predicted reset remains in this diagnostic
mask, unlike the original acceptance metric; do not treat these residuals
as exclusively subthreshold physiology or as evidence for a specific
ion channel. Do not change the prior acceptance criteria.

This diagnosis can motivate future hypotheses, not tune or validate
them against these disclosed traces. No raw signal, donor information
or fitted model is promoted. A future candidate must be tested on
a new independently selected cohort.

```sh
python -m data.empirical.human_patchseq.l1_prospective_timing_diagnosis --output artifacts/human-l1-timing-diagnosis.json
```
