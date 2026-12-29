# Prospective matched biological repeat-reference comparison

Status: additive evaluation-only proposal. No fit, new recording, real
forecast, biological pass or model promotion. Parent reference:
`ec323e574a7aa60b3f66ba1eb1afffa59a13b1ae` (#606).

[The repeatability protocol](HUMAN_REPEATABILITY_VALIDATION_PROTOCOL.md)
(#601) and [exact-repeat reference report](HUMAN_EXACT_REPEAT_REFERENCE.md)
(#606) separate biological repeatability from historical point-trajectory
requirements. #606 reports observed-to-observed pair differences. The
[prospective first-event protocol](HUMAN_L1_FIRST_EVENT_PROTOCOL.md) and
[execution adapter](HUMAN_L1_FIRST_EVENT_EXECUTION.md) (#523/#524) score
locked, training-only forecasts, while #350 scores count distributions.
None compares these proper predictive losses with matched targets from
an exact-command biological-repeat reference. The new report fills that
descriptive gap; it does not alter or relabel any existing criterion or
historical failure. It does not replace the original training-only controls.

## Scope and external locks

Initially admit only a predeclared, separately scored near-threshold 1 s
or suprathreshold 1 s square-current stratum, using the existing fixed
1,000 ms first-event scorer. No mixed strata, 2 s records or fluctuating
inputs in this implementation. All #601 source, license, exact physical
command, observation-context, recording-QC and split requirements remain
external prerequisites. Use #606's reviewed inventory and complete accepted
heldout membership; at least four accepted repeats per eligible reference
group. Keep every planned/excluded/insufficient group and repeat in the
coverage ledger. An incomplete or dropout observation is never silence.
No reuse of the failed 2 s stimulus-QC originals or disclosed training/heldout
outcomes for an allegedly fresh evaluation.

The privately retained forecast packet has schema
`prospective_repeat_comparison_forecast_v1`, stratum, 1 s horizon, reviewed
inventory/source/heldout digests and exactly one row for every accepted
repeat in every reference-qualified group. Each row includes private cell,
group and repeat keys and a precommitted disposition. A predicted row
contains the sorted first-event support and probabilities, a separate
silent mass, and the sorted discrete count support and probabilities.
These marginals must agree on probability of silence (arithmetic tolerance
1e-10 only, not a biological threshold); this does not establish a joint
distribution. An explicitly abstained row has a fixed registered reason
and null forecast fields. No omitted or replacement rows, post-score
abstentions, candidate choice, fitting or forecast repair.

Expected canonical SHA-256 pins for the reviewed inventory, source inventory,
heldout lock and complete forecast packet must be supplied by an independent
upstream review completed before any outcome is scored, not computed anew
from the caller's input. Canonical JSON sorts keys, uses compact separators
and ASCII escaping, and disallows nonfinite numbers. The function checks
binding/schema/membership, verifies the forecast packet before joining
outcomes and reuses the prior complete-horizon/event guards. A digest is not
a signature, authorization, proof of chronological separation or independent
biological QC. An upstream reviewer must establish those facts. Existing
#523/#524 archives do not necessarily provide coherent locked count forecasts;
do not retrofit this packet from already opened holdouts. Qualify a new
prospective study first. No actual source or model access occurs here.

## Matched losses

For each accepted heldout observation, a separate descriptive reference
distribution consists of all *other* accepted repeats of that identical
command, equally weighted. Divide integer event frequencies once by the
number of other repeats, preserving exact degenerate zero-loss references.
The target itself never enters its peer
distribution. Both the frozen candidate and this leave-one-repeat-out peer
distribution are scored against the identical target. The peer reference
uses heldout outcomes only after locking the candidate, is not a deployable
predictive method and must never tune a model or decide a threshold. Its
finite-repeat sampling variability and dependence are not an irreducible
biological error floor.

- Presence: endpoint any-event Brier loss, all paired complete observations.
  Count and first-event marginals agree in predicted silence probability.
- Count: discrete CRPS, including zero observed count after complete QC.
- First event: time-normalized integrated Brier score (IBS), including
  silence; lower is better. An event exactly at 1,000 ms differs from
  silence in endpoint Brier even if the integral cannot distinguish them.
- Conditional first-event latency: restrict to observed firing targets
  with at least one other firing repeat and positive candidate firing
  mass. Condition each distribution on firing, retaining normalized event
  masses and zero silent mass. The existing first-event scorer's IBS times
  1,000 ms equals the conditional continuous latency CRPS in milliseconds.
  This is a proper distributional loss within that conditional scope, not
  a mean trajectory timing error. Missing forecasts, zero candidate event
  mass, entirely silent groups and single observed firing repeats cannot
  silently become precise predictions; retain the explicit unconditional
  outcomes and all conditional support/omission counts. Do not impute
  absent latencies.

Report candidate and matched peer means and the signed paired loss
difference (candidate minus peer): average targets inside each group,
groups inside each contributing cell, then equally over cells. Only then
compute candidate loss divided by peer loss; when peer loss is exactly
zero the ratio is null (even if candidate loss is zero), no epsilon/clip.
A nonfinite ratio is likewise null; no paired support gives null scores.
Any prelocked abstentions are recorded and not scored; the paired ratio
is only over common supported targets, not a score over the unscored
planned cohort. Conditional latency likewise has separate coverage; it
must never be interpreted as full-cohort precision.

Overlapping peer distributions and repeated sweeps are dependent. Neither
pair nor target count is an independent human sample size. Report the
three-cell exploratory count condition only, not a pass. For at least
three contributing cells, the leave-one-cell-out range of paired mean
differences is descriptive sensitivity, *not* a confidence interval or
donor-level inference. Independent donor designs and predeclared power
remain separate. No statistical or biological acceptance threshold is set
by any ratio, and no historical threshold or failure is overridden.
Publish sanitized aggregate only; no private keys, digests or event times.

## Fabricated checks

The fixed candidate has probability 0.5 of silence, and 0.25 each at
100/300 ms; count probabilities 0.5 at zero, 0.25 each at one/three.
Invented target repetitions contain no events, no events, one event at
100 ms, and three events at 300/400/500 ms. Candidate/peer mean losses:
presence Brier 1/4 vs 4/9; count CRPS 5/8 vs 10/9; first-event IBS
17/80 vs 17/45; conditional latency CRPS 50 vs 200 ms (two supported
firing targets). These are analytic arithmetic fixtures, not measured or
trained human forecasts. Unequal group/cell fixtures demonstrate that
unconditional scores are not pooled; all-silent and single-firing fixtures
test conditional omission and the zero denominator. Additional fixtures
guard lock ordering, altered membership, cohort/forecast mass coherence,
type and size checks, dropout, unsupported strata/horizons, exclusions,
source binding, order invariance and sanitized output. The cell-deletion
fixture verifies a descriptive range rather than a sweep-bootstrap CI.

Pinned reused implementation (Git blobs at #606 merge):
- `data/empirical/human_patchseq/repeat_reference.py`:
  `29dccfb76e1e2b0e09d0bd1c7aa6d18b5b6108d4`.
- `data/empirical/human_patchseq/first_event_forecast.py`:
  `7b2b517686b4b41d68e66988ded649cdde630603`.
- `data/empirical/human_patchseq/count_distribution.py`:
  `843a0d3173dd43245d7e3bd8fa30c99d1375a56c`.
The first-event execution adapter is read-only design precedent, not a
runtime dependency. No existing scorer, gate, solver, source registry,
acquisition code or model is changed.
