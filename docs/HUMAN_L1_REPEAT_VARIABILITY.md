# Repeat-to-repeat human L1 variability diagnostic

The [inward-current](HUMAN_L1_PROSPECTIVE_METADATA.md) and
[dual-adaptation](HUMAN_L1_DUAL_ADAPTATION_HYPOTHESIS.md) experiments
both failed strict firing-time criteria. Rather than adding more
parameters, quantify variability among accepted positive repeats from
the two already disclosed cohorts. The aggregate reports (workflow
51382124349 artifact 17684210721 and workflow 51395255206 artifact
17688213319) contain 15 groups of at least two accepted observations
at an identical grouped step pA, 35 observations in seven files, and
27 unordered within-group pairs. Eleven groups have different observed
qualified spike counts. Three other files contain no such accepted
group; preserve their inventory but do not redownload them.

The committed pin includes the two aggregate report SHA-256 values, all
ten asset pins and accepted current-group sweep IDs/counts. No trial is
selected for the amount of variability; silent and equal-count groups
are included. Reacquire only the seven pinned files in two bounded jobs
(107,354,299 and 213,852,145 bytes), verify raw hash and use the existing
prospective source inspection and QC, independently reproducing the
full accepted group inventory of the replayed files. No fitting or
source reclassification.

For each unordered pair within a same-cell identical nominal step group,
measure absolute count difference, observed 5-ms event F1 with the
existing chronological one-to-one matcher, signed first-event difference
(second sweep minus first, only when both fired), and median ISI when
defined. Report group count range and sample standard deviation. Include
initial membrane voltage and holding current differences; label the
pair near matched when |holding difference| ≤1 pA and |initial voltage
difference| ≤1 mV, and exact reduced-model inputs only when both scalar
values equal exactly (nominal step already equal). Neither condition
proves equal full waveform, unobserved state or absence of recording
variability. Do not treat pairwise repeat-as-predictor F1 as a true
biological ceiling; include silence separately.

For an exact reduced-input pair only, a fixed deterministic count
prediction must have mean absolute count error at least half the
observed count difference by the triangle inequality. This conditional
pair bound does not apply to merely near-matched pairs, and pair
averages (overlapping repeats) are descriptive, not independent
statistical tests. No causal inference about intrinsic noise, no
altered thresholds or model promotion. Use the result to decide if
additional state/initialization or distributional predictions deserve
prospective testing with fresh data.

## Actual repeat variability results

[PR #348, workflow 51398122219](https://github.com/Adeliae135/connectome-brain-agent/actions/runs/51398122219),
artifacts 17689648021 and 17690880955, independently reproduced the
complete seven-file accepted inventories (321,206,444 downloaded bytes)
and all 27 pairs; each of the two jobs passed 25 tests.

| Scope | Pairs | Count differed | Mean abs count difference | Mean event F1 |
|---|---:|---:|---:|---:|
| All nominally repeated pairs | 27 | 19 | 1.222 | .324 |
| At least one trial spiking | 24 | 19 | 1.375 | .240 |
| Near-matched initial input | 22 | 16 | 1.182 | .342 |
| Near-matched, at least one spiking | 19 | 16 | 1.368 | .238 |
| Exact reduced-model inputs | 1 | 0 | 0 | 1 |

Holding-current differences were zero for all 27 pairs. Initial
membrane voltage differences reached 4.75 mV. Eleven of fifteen groups
had variable counts. The mean absolute first-event difference across
20 pairs where both fired was 22.152 ms (26.82 ms for 15 near-matched
both-fired pairs); the maximum was 303.02 ms for two 50 pA sweeps of
16826259, with holding delta zero and initial voltage delta -0.219 mV.
For the 80 pA repeated group in another cell, two 25-spike repeats had
event F1 1.0 but other repeat pairs of almost the same counts had F1
near .12. Only one pair had exact reduced-model inputs and it was silent
in both, giving count MAE lower bound zero. No spiking exact-input pair
supports an intrinsic noise floor. These overlapping-pair descriptive
statistics do not establish an irreducible stochastic mechanism.

Next: compare prospective training-only probabilistic count forecasts
and deterministic/empirical controls using proper scores without
changing any biological fit criterion.
