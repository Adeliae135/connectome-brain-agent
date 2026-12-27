# Prospective 19-second variable-current noise calibration

**Synthetic-only engineering diagnostic; no real adapter, new raw access, fit,
heldout result or biological/model promotion.** Both previously described
MTG L3 Noise1 and Noise2 responses are now training-only forever; they
cannot be reused as a fresh validation group. The original one-second
long-square scope and all acceptance criteria are unchanged. This document
does not publish source identifiers or individual traces.

## Existing code and distinct role

Pinned original source: main eef49a2eb11fdabca0266f55d222aef3043a6a24,
tree 556c557c4e94000f1a1e49fa9e6ecbc4d4ddb776. Reuse
additional_active.py blob bb6b15afc97e8516ae1d06f8b1acd501cce7a962
for six AdEx parameter bounds, Euler equation, cutoff and reset,
native event detector, chronological F1 and fixed default.
Reuse the verified synthetic-only multi-protocol anchor diagnostic
(blob 17e6875d37fb41af3b078994a8342aac9563f9e6) for pure synthetic proper
scores, not as a real adapter; its original scope/gates are untouched.
Prior staged rheobase review a22a53ce024779dd79c1f36937991d36df68f414
and stochastic AdEx review 3ce549da58a3cce5aa031250ba4f57fc7a87876a:
verify exact content before any subsequent implementation. The present
packet tests full trajectories rather than repeating the first-event-only
synthetic anchor or implementing another optimizer.

## Future real-source contract (requires separate review)

Before opening new response outcomes, verify source authorization, hash,
version and file-level integrity, actual native paired current/voltage
axes, explicit input units and conversion factors/offset, complete response
horizon and distinct sweep identity. Never infer scale, use donor/clinical
metadata, or export raw/per-sweep records. Keep full command digests,
crosswalk and receipt private. Provider manual QC unknown remains
exploratory rather than independent biological validation.

The existing described noise source has two groups, four distinct repeats
each, physically identical absolute current trajectories within each group
including holding/test history, paired relative 50-kHz axes, a 19,000-ms
contiguous first-to-last sustained block horizon and 100-ms available
pre/post windows. Different recorded trial clock origins are not different
relative waveforms when pair axes align. Do not assume that all hidden
initial states are identical; use causally measured pre-window baseline
and retain uncertainty. Independently verify all these conditions,
including 950,000 native interval samples in the exact horizon, before
any future actual adaptation. Do not subtract holding and add it again.
Use only a predeclared initial voltage from pre-window and w=0 as in the
legacy numerical reference; investigate alternate initial-state protocols
separately, not a fitted leakage adjustment.

Require all four technically accepted distinct repeats per exact full
command group; if truncated, nonfinite, unstable pre-baseline, ambiguous
event, zero-flatline dropout, missing manual-QC provenance for independent
qualification, or unverifiable paired scale, fail closed. Reuse the
original native spike detector and applicable quality checks; do not
silently change amplitude/time cutoffs. Use both complete noise groups
only as training calibration. The prior disclosed aggregate is descriptive
evidence, not a parameter target used to select exclusions. No
long-square heldout response or previously excluded >250-pA response
may be used for this branch. No fitting or heldout selection was performed.

## Variable-current numerical reference

At native 0.02 ms, each current value represents one piecewise-constant
interval. On an exact 0.01-ms common lattice, overlap-average onto the
0.1-, 0.05-, or 0.02-ms solver intervals. In particular 0.05/0.02 is not
an integer, so reshape-and-average native samples directly would be
incorrect. Check exact full horizon divisibility and charge conservation
against absolute-current magnitude. This does not preserve the peaks of
sub-grid pulses or establish nonlinear convergence.

Use the exact original six-parameter AdEx equation, cutoff -20 mV,
Euler update, adaptation reset/increment and no new refractory state.
C/gL/EL frozen from the authorized same-cell negative **training**
procedure only; no passive holdout tuning. Reference implementation
supports one synthetic trajectory and a bounded 19s native array.
Spikes at solver step end are chronological, with the observation horizon
half-open [0,H); a solver crossing exactly H is excluded (no observed
sample at H). Relative timing uses the same horizon origin. Require an
unambiguous subthreshold initial state and complete native trace; report
discretization limits at the final native interval without treating absent
data as no event. Compare voltage only at actual common 0.1-ms left-edge
sample times, no interpolation of native observations. Use an observed-only
subthreshold mask excluding fixed +/-2 ms around actual detected spikes,
require >=0.5 coverage; predicted events cannot erase voltage errors.
This is a distinct training objective, not a replacement for the existing
long-square voltage score.

For numerical admissibility, require equal full-horizon spike counts,
max absolute corresponding chronological spike time difference <=0.5 ms,
and common-grid voltage RMSE <=0.5 mV against the finest 0.02-ms reference
for BOTH 0.1 and 0.05 ms, with fixed observed-only mask. No response
dependent alignment, time warping or count-only acceptance. This is a
strict engineering check, not a claim that the finest grid is ground
truth. A failed numerical check stops the actual acquisition-to-fit
transition; preserve the failure. Before any real fit, independently
review a finer-grid or step-localization strategy and a predeclared new
synthetic convergence suite; do not relax these checks after seeing
outcomes or retune the disclosed noise data.

## Frozen candidate design, not executed

Only after an independently reviewed source adapter and numerical
qualification, define a bounded deterministic training search within
unchanged original six-parameter bounds. Default AdEx with the same
frozen passive and causal initial state is the fixed primary comparator.
The frozen-passive LIF is a separate original-scope reference only if
its variable-current numerical adapter is reviewed. Use fixed seed
20261223. Candidate budget: default plus 16 uniform global draws, then
8 fixed +/-15% bounded local draws around the deterministic training
winner, total 25 (deduplicate exact vectors without replacement). Preserve
default and each stage result; one run, no further search or alternate
loss after results. If the reviewed numerical implementation cannot
complete all candidates within 600s own free CPU, abstain and retain
completed diagnostics rather than cherry-pick partial comparisons. This
budget is a proposed new calibration-only procedure, not a change to
the original 256+128 long-square optimizer.

For each complete trial, objective:
  |N_pred-N_obs|/max(3,N_obs) + (1-F1_5ms) +
  first_error_term + subthreshold_RMSE/5mV;
first term is min(|first_pred-first_obs|/10ms,10) if both fire, 10 if
only one fires, 0 if both silent. Mean repeats within exact command
group, then equal-weight groups. Preserve count error, missed/extra
events, conditional first event denominator, voltage RMSE and coverage.
Require each trial count error <=max(2,20% actual), chronological +/-5ms
F1>=0.5, first event error <=10ms or both silent, voltage RMSE<=5mV,
coverage>=0.5; require active observations and corresponding predicted
firing, no bound hit and >=10% training composite gain against predefined
default with nonzero denominator. Require numerical qualification of
both comparator and selected candidate before claiming a training
candidate. These strict numeric checks are calibration admission only,
not an original heldout gate pass; no real model is selected here.
If no training-eligible feasible candidate, preserve negative and stop.

Separate conditional stochastic study ONLY after deterministic numerical
qualification and independent review of the pinned prior stochastic
parameter/units/seed contract. Freeze deterministic parameters; select
only the single previously specified current-noise scale using four
equally spaced values including zero within its verified prior bounds;
if prior parameterization or bounds cannot be verified, abstain, do not
invent a substitute. Use eight independent draws per conditioned
training repeat for each scale and a final predeclared 32-draw report
for the selected scale and zero-noise comparator, no re-selection.
Use independent seed domains by stage/source/group/repeat/draw; freeze a
common random number for each matched scale comparison but never reuse
training seeds for a prospective test. If a current-white-noise SDE is
reviewed, Wiener increments must scale sqrt(dt), with shared independent
10-us lattice increments summed to each coarser grid for coupled numerical
comparison, not iid equal-amplitude current at different dt. Preserve
the prior exact stochastic convention if different; no silent conversion.

For complete trajectories, separate proper scores: first-event CDF
integrated Brier normalized by H, any-event endpoint Brier, and count
CRPS = mean |N-y| - 0.5 mean |N-N'|; preserve no-event censoring, coherent
event/count outcome and complete horizon. Use fixed equal weights per
group and no outcome-dependent selection. A linear time-axis normalization
u=t/H leaves normalized integrated Brier and endpoint/count scores
unchanged; the present synthetic module reuses the prior pure scoring
routine on length-1 normalized time, NOT truncating 19s or changing
physical-latency criteria. Actual 19s probability scoring needs separately
reviewed implementation before real use. Require no training worsening
of any of the three scores and >=10% gain in at least one nonzero
comparator score; retain voltage and firing constraints independently.
Within-source calibration scores are not generalization or an original
deterministic gate. Abstain on missing repeats, underfiring, unresolved
numerical drift, or no feasible candidate; no extra variant search.
An independently preregistered new authorized source with distinct
waveforms/cells and untouched outcomes is required for validation;
no reuse of these eight disclosed training repeats as test.

## Actual synthetic tests and negative stress result

13 discoverable unit tests passed on Dot CPU (2.478 s) in memory; exact
one-second constant-square parity with legacy simulator at two fixed
current levels; native units/scale and holding, exact relative-axis
alignment, noninteger-grid interval charge overlap, 19s complete native
axis and proper-score analytic fixture, real/nontraining refusal,
observed-only mask and missing/spurious event losses, coherent
half-open event handling, group-balanced objective with all-silent
abstention, ambiguity refusal, and three-grid numerical tests.
The 19s subthreshold synthetic sinusoidal control completed and met
numerical checks at all three grids. In a separate **predeclared synthetic
spiking stress**, fixed default AdEx and passive (200 pF,10 nS,-65 mV),
three long sinusoidal current blocks, no search or biological waveform:
0.1/0.05/0.02 ms produced 146/147/147 events. At 0.1 vs 0.02 count
mismatch and common-grid RMSE 3.991242507 mV; at 0.05 vs 0.02 equal
counts but max corresponding event displacement 20.160 ms and RMSE
3.150070874 mV. Both fail the predeclared numerical gate. This retained
negative result demonstrates why count-only evaluation and a coarse
solver cannot establish timing convergence even on synthetic inputs.
Do not fit the actual disclosed human noise recordings with this
unqualified numerical implementation. No raw access, actual candidate
selection, heldout evaluation, model promotion, or original gate change.
