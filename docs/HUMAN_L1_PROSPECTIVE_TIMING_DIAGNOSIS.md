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

## Actual frozen replay results

[PR #345, workflow 51386144714](https://github.com/Adeliae135/connectome-brain-agent/actions/runs/51386144714),
artifact 17683598764, reproduced the full eleven disclosed per-sweep
comparisons on four pinned NWBs without an optimizer; 24 tests passed.
Among 67 actual events, voltage-aware AdEx predicted 54 (13 matched,
54 missed, 41 extra), versus inward AdEx predicted 57 (11 matched,
56 missed, 46 extra), under the same chronological ±5 ms criterion.
Three actual-spiking sweeps had zero predicted spikes in the control,
one in the inward model. Timing error has both positive and negative signs
and cannot be explained by a single constant delay.

The five sweeps with at least two events in the observation and both
predictions had longer predicted median inter-spike intervals:

| Asset and current | Observed ISI ms | Control | Inward |
|---|---:|---:|---:|
| d2edf9af 110 pA | 66.62 | 102.50 | 93.70 |
| d2edf9af 170 pA | 33.92 | 46.00 | 45.10 |
| ea8d4b09 70 pA | 70.96 | 221.20 | 150.25 |
| 543e4c81 20 pA repeat 1 | 119.20 | 332.40 | 332.40 |
| 543e4c81 20 pA repeat 2 | 166.48 | 332.40 | 332.40 |

At 170 pA the first quarter contained three actual spikes versus 13
control and ten inward spikes; the remaining quarters contained 21
actual versus 16 predicted for either model. At 110 pA the first quarter
contained three actual versus six and five predicted. At 60 pA the
inward model predicted the correct count of one but onset was 100.68 ms
late. The two heldout 20 pA repeats had distinct actual counts/ISI while
the model predictions were nearly identical. Observed-only voltage
residuals remained negative in ten of eleven sweeps for both fits,
but 2–10 ms recovery residual signs varied, including roughly +7.8
and +9.8 mV in the 20 pA repeats. These are diagnostic residuals, not
proof of an ion-channel defect. Test an explicit multi-timescale
adaptation candidate prospectively rather than tuning here.
