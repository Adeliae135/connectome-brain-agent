# Separate high-range L3 current-step exploratory calibration

**Actual one-cell fitting result, separate scope, failed active engineering
gate.** The original intended newer MTG L3 file was absent from the
private Dot workspace at preflight; no new download or source retry.
The existing older L3 same-cell original was authorized separately.
No original low-range gate or criteria changed; no donor-independent
or human model validation or promotion. Original source identifiers
and raw waveforms are not included.

## Source integrity and prospective scope

One previously acquired authorized L3 original, 31,079,063 bytes,
regular private file, exact original acquisition receipt digest and source
content verified before and after. Original pinned aggregate QC
summary unchanged; provider manual QC unconfirmed. Existing paired
50kHz V/A recordings, native conversion and axes verified as in
original fit. Prior same-cell lower-range outcomes are disclosed;
prior QC summary had no high-range positive physiological outcome
summary and original fitter excluded >250 pA responses. This is a
fresh command-level exploratory stratum only, not independent
population evidence.

Fixed independent scope 250<I<=500 pA, exact one-second waveform,
original current-step classifier and measured integer pA*1000 level
keys. Stimulus-only plan locked before response: 14 distinct high
groups, 10 training groups (14 sweeps), four heldout groups (15 sweeps).
Sorted group ranks i%3==1 excluding last rank assigned holdout, all
repeats at each level together. Previously locked four negative TRAIN
and eight lower positive TRAIN anchors fixed; original negative
heldout one and lower heldout four never opened. No L4/noise/other
protocol response read. Separate role lock SHA256
017233d1a1b883e362aceff99e82b36564ebbda5e67070ba65674193a77134f9.
No range widening, no immutable source change, no tuning after
heldout. Source digest and candidate vector digest retained privately.

Use original negative TRAIN only to recompute frozen passive values.
Exact prior training RMSE match required; no negative holdout use.
Lower TRAIN anchors all accepted, fixed. For separate high range,
the original capped positive gate remains unchanged: use original
native positive quality checks, dropout diagnostic and active read
with explicit prespecified high-level allowlist, not a change to
the original <=250 pA adapter. Reject incomplete/ambiguous/nonfinite
records; no response-dependent group exclusion. Original active
training objective, bounds, seed 20261223, 256 global+128 local draws;
one run, own free CPU cap 120s. Freeze selected candidate before
opening new high holdout responses. Fixed default AdEx and
frozen-passive LIF controls. No training on prior heldouts.

## Actual result

Passive negative TRAIN four/four accepted, training RMSE
0.47201085768 mV exact prior value, optimizer success/non-bound.
Eight/eight lower positive TRAIN silent; high TRAIN 14/14 accepted,
10 firing and four silent, all ten groups present. Fixed optimizer
training loss default 1.39985238095 to fitted 0.30219788360,
non-bound, active search 2.17258s. Candidate frozen before high-range
holdout; no additional candidate or loss search.

High-range holdout: 15/15 accepted, four/four groups present, 14
spiking sweeps and one silent; observed 22 spikes. Fitted predicted
22 total, level-balanced count MAE 0.5 vs default AdEx 4.0 and
frozen-passive LIF 8.0 (87.5% and 93.75% improvement), count
criterion 15/15. However matched events within +/-5ms: **zero**,
22 misses and 22 extras, micro F1=0. The level-balanced F1 .25
includes a silent group, not spike matching. Conditional first-event
absolute error mean 21.0444444ms across nine both-fired sweeps;
not an unconditional latency metric. Voltage RMSE level-balanced
5.80399655mV, min coverage 0.9759, mean 0.9882173.
Latency criterion 1/15 (silent), event criterion 1/15 (silent),
voltage 6/15, coverage 15/15, all numeric checks only 1/15 (silent),
**0/14 spiking sweeps pass**.

Default comparator 80 predicted, four matched, level-balanced
count MAE4, conditional first error8.0222ms (nine), voltage RMSE
5.49525mV. LIF132 predicted,3 matched, count MAE8, conditional
first error19.42ms (four), voltage RMSE5.53391mV. Both pass only
the one silent sweep. Coverage and all other denominators are in
the aggregate receipt.

Predeclared numeric admission: count error<=max(2,20% actual);
first<=10ms or both silent; chronological +/-5ms F1>=.5;
subthreshold voltage RMSE<=5mV and coverage>=.5; all four levels;
>=10% count gain over both default and frozen-passive LIF with
nonzero denominators; no candidate bound hit; nonvacuous spiking
holdout. Count gain, coverage, all groups and nonvacuity succeeded,
but individual timing and voltage failed. **Separate high-range
engineering gate FAIL.** Matching total counts is not timing
reconstruction. No original low-range validation pass or biological
promotion. These high holdout outcomes are now disclosed forever
and cannot serve as a fresh evaluation or tuning target.

## Reproducibility and limitations

Public original source pins: main
eef49a2eb11fdabca0266f55d222aef3043a6a24, tree
556c557c4e94000f1a1e49fa9e6ecbc4d4ddb776. Existing helpers:
acquire.py 167c6c97378bd80a4a284d81693a7f441ee7d962;
calibrate_passive.py 92c35afd6c0e1615ff292fc6d16420a5cdc79872;
additional_active.py bb6b15afc97e8516ae1d06f8b1acd501cce7a962;
l1_raw_calibration.py 5e5cb1bfdaff81cbdc6ff02d008d69bf9ebd4f6d;
l1_active_calibration.py 0a870d761e540c31f684c1557d4f86260b43c62c;
future_recording_qc.py 46f7be38daca86a233b1d7de82b1c48bdbaa406c.
Exact executed private replay script SHA256
f51fd1dd96d041b8f2350c73cb46a992d636dee9fa7bf49acf5f8723d89a0d97,
117,657 bytes, contains local source pins/paths and is NOT published.
Aggregate result and lock are provenance record; actual replay
requires separately authorized local original and private receipt.
No new acquisition, paid/shared/GPU or long variable-current solve.

The failure motivates only a prospectively fixed new training-side
timing/voltage/count objective and a genuinely untouched comparison
source/conditions. Do not tune to the above heldout, reinterpret
count agreement as firing precision, or widen original gates.
