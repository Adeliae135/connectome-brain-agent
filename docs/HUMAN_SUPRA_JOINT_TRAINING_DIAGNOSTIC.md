# Prospective joint timing, voltage and count training objective

**Synthetic-only objective/selection tests, actual L4 stimulus-only
eligibility; no new fit or high response read.** Earlier same-cell L3
separate 250–500 pA study showed count MAE improvement but zero matched
spikes and voltage failures. These disclosed outcomes motivate
measurement completeness, not parameter/weight tuning or fresh
validation. Never use those L3 heldouts, previous lower holdouts, or
disclosed noise for tuning. The original <=250 pA long-square criterion
and all thresholds remain unchanged.

## Independent L4 stimulus-only plan

One separate previously authorized older L4 source, 25,610,671 bytes,
exact prior private receipt and pinned aggregate QC verified before
stimulus-only plan. Provider manual-QC unconfirmed; prior QC summary
contains protocol/finite counts, not high-range positive physiological
summary, and original fitter excluded >250 pA responses. This is
separate current-group exploratory evaluation, not independent donors.
Original source identifier and digest withheld from public receipt.

Prespecified 250<I<=500pA exact 1s measured level scope and original
rank rule: exactly five distinct levels eligible, four TRAIN groups
(eight sweeps), one HOLDOUT group (five sweeps), all 13 previous
out-of-range steps in scoped range. Prior negative TRAIN four and lower
positive TRAIN 15 (ten groups) fixed anchors; old negative heldout two
and lower heldout five excluded. Exact stimulus-only role lock
SHA256 081ad60c22fda3d2a6d0a118d6e991f0a72a3e44d1634da8c65936e14186c64f.
All repeats at a level kept together. No physiological response read
to produce this plan; high-range observed firing/silence is UNKNOWN.
Single heldout current group limits across-intensity inference. No
second fit authorized yet; if source/lock/exposure cannot be reverified,
or all held outcomes silent, no active claim. Do not widen range or
replace this group.

## Prospective training-only objective and guard

For a separately reviewed real adapter, recompute original same-cell
passive parameters from its locked negative TRAIN only; compare fixed
prior training result, require non-bound success, no old holdout.
Read only previously locked lower TRAIN anchors (all 15 if accepted)
and high TRAIN (eight). Original native unit/axis/baseline/ambiguity
quality and dropout diagnostic unchanged; independent >250 read
allowlist, do not change the <=250 gate. If any planned group missing,
no actual high TRAIN firing, no silent/firing training support or
unverifiable units/axes, abstain before candidate/heldout. Preserve
all rejections and denominator; do not reinterpret an excluded or
missing response as silence.

Reuse exact legacy AdEx solver/bounds/default/event matcher. One
complete native 50-kHz one-second training observation, compare
voltage on exact common 0.1-ms left-edge grid (native every fifth
sample only if confirmed aligned, model trace before final endpoint).
No interpolation or guessed unit; if unsupported sampling, abstain.
Use original event times and original solver endpoint convention
(predicted event exactly at 1000ms counts as in original comparison).
Training mask excludes observed spikes +/-2ms and observed voltage
at/above cutoff, coverage>=.5; **do not mask predicted spikes**,
so extra predicted events cannot erase voltage error. The existing
heldout validation union-of-actual-and-predicted spike mask remains
exactly unchanged; this is a more constrained training score only.

Equal-weight joint loss per complete training sweep:
- normalized count = abs(N_pred-N_obs)/max(3,N_obs);
- event loss = 1 - chronological one-to-one F1 within +/-5ms;
- first term = min(abs(first_pred-first_obs)/10ms,10) if both fire,
  10 if only one fires, zero if both silent;
- observed-only subthreshold RMSE/5mV.
Mean repeated sweeps within exact level group, then groups equally.
No weights tuned to the disclosed L3 heldout. Count/presence/coverage
hard training guard: count error<=max(2,20% actual), exact firing/silence
agreement, coverage>=.5; require both silent/firing observations and
nonzero high-range training firing. Prevent timing-only underfire.

Fixed search exactly same seeded global/refine bank as original:
default plus 256 uniform original-bound candidates with seed
20261223; choose lowest joint objective among non-bound candidates
meeting all per-sweep count/presence/coverage guards and training
nonvacuity. If none, abstain (no additional search).
Refinement center plus 128 fixed +/-15% bound-range draws from
same continued seed, clip as original. Candidate bank total 386
entries including center duplicate; fixed tie-break by original
bank order. Among entire bank, choose lowest joint objective if
non-bound, all train sweeps also meet +/-5ms F1>=.5, first<=10ms
or both silent, observed-only RMSE<=5mV with coverage>=.5 and
joint score at least 10% better than fixed nonzero default. If none,
retain training failure, do not open holdout or adjust weights/search.
The candidate is training-only and not a model promotion.

Future actual implementation, separately authorized: evaluate legacy
record=True trajectories in fixed batches of eight candidate vectors
for all locked train sweeps only, release batch traces/events after
score. At 23 sweeps and 10,001 samples, float64 trace ~14.72 MB and
boolean event grid ~1.84 MB per candidate batch; cap working recorded
arrays conservatively <128 MB, verify resource availability and
one 120s own-free-CPU cap. No expensive 19s solve or GPU. If any
candidate batch/budget incomplete, no partial-bank selection.
This plan does not implement a real adapter or execute a search; the
synthetic scorer only verifies logic and regenerates exact parameter
banks. Do not apply it to real origin by changing a label.

Only after root review and complete training candidate freeze, open
the newly unexamined high holdout once. Fixed default AdEx and frozen
passive LIF comparisons with original count/first/event/voltage/
coverage thresholds, original heldout union mask, both >=10% count
MAE gain, no bound hit, all planned held groups present and nonzero
observed high holdout firing. Separate high-range exploratory gate
only, no original validation promotion. A failure is retained with
all denominators, no alternative fit or new holdout. L3 old
count-only result and L4 new joint result would be different cells,
so no causal claim of objective superiority over original fitted
objective; a controlled same-TRAIN equal-budget comparison would
need separate prospective design, not another search after outcome.

## Actual synthetic unit tests

Seven discoverable tests passed0.072s on own Dot CPU; synthetic-only:
equal-count timing shift fails; firing/silence mismatch and count
guard; predicted spikes do not hide their voltage error; insufficient
coverage; group-balanced nonvacuity and missing role refusal;
real/heldout/invalid axis refusal; exact reproduction of seeded
256+128 candidate banks and coarse/final eligibility/abstention.
No model fit, biological result, holdout response, source download,
or default change. Actual result status remains stimulus-only
eligibility, no high physiological outcomes.
