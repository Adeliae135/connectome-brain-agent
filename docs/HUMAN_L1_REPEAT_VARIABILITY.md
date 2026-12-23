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
