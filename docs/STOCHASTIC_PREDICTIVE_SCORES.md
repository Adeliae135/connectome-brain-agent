# Prospective stochastic predictive scoring (V2)

This standalone CPU evaluation module is additive and opt-in. It consumes
already-authorized, independently frozen model-only forecasts and matched
held observations. It does not acquire recordings, choose conditions, split
responses, fit, simulate, generate randomness, change an existing gate or
promote models. It must not be invoked against an old consumed or previously
sealed response scope. Original legacy waveform/event/coverage acceptance
and deterministic baseline remain independent and unchanged.

## Overlap and scope

At main 0d9920befd7ec590710e6d5fb6a8d8ea51c05e37, the existing
data/empirical/human_patchseq/count_distribution.py (blob
843a0d3173dd43245d7e3bd8fa30c99d1375a56c) computes weighted empirical
count CRPS, any-spike Brier, and TRAIN residual/nearest-command calibration.
That remains the weighted-forecast API. The new module is for uniformly
weighted point-mass forecasts or externally established i.i.d. ensemble
draws; empirical count RPS is reported alongside its fair Monte Carlo
estimate, not a new weighted calibration model. Tests compare the integer
empirical RPS to the existing weighted empirical CRPS.

The existing evaluation/repeat_calibrated_passive.py (blob
65f58eb2d28eeab380c57380b93d0ccaa8d3ad4d) performs independent passive
reference and deterministic functional checks; the existing repeat_reference
module describes biological repeatability. Neither is changed. No package
default import/export, dependency, CI workflow or runtime model is changed.

## Forecast and observation contract

A caller supplies identical immutable cell, condition and unique physical
sweep keys, a model-only EnsembleDesign and ordered, disjoint WindowSpecs.
All tick intervals are half-open [start_tick, stop_tick). The native integer
tick definition and command identity are established by upstream source
review. Prespecified voltage ticks are strictly increasing, and fixed event
bins exactly divide each window. An event at start is included; stop is
excluded. An empty event tuple means no spike, not missing data. Multiple
events in one occupancy bin count once for that metric, but must have
distinct native ticks and remain separate for count. An empty voltage grid
is an explicit event-only window; at least one voltage-support window must
exist in each sweep. No candidate- or outcome-derived mask is created here.

Forecast arrays are member-major finite mV tuples, same independent draw
identity and order across every window. Exact point mass has one member;
stochastic forecasts use 2 through 256 equally weighted declared i.i.d.
members. Unique lowercase SHA256 draw keys are provenance labels, not
proof of independence. Do not use correlated paths, repeated seed states,
posterior importance weights, or common random numbers within one claimed
i.i.d. ensemble. Shared innovations across separately scored model arms
are allowed if upstream protocol explicitly allows paired design; never
treat them as extra independent biological sweeps.

Before held I/O the root must independently validate and pin the exact
model-only forecast, including external source/current/window/role/seed
and verified closure. forecast_sha256 hashes canonical ASCII length-prefixed
keys, immutable specs, ordered draw keys, exact native ticks and finite
big-endian float64 prediction values (including signed zero), with a domain
separator. Integer-valued voltage inputs must convert exactly to finite
float64 (nonrepresentable integers are rejected, not silently rounded). This binds the supplied content, not a signature or permission.
score_sweep requires that independently pinned expected hash and verifies
it before accessing the observation object. The matched observation is
separately content-hashed, so paired model differences reject different
outcomes even under the same sweep key. No held response contributes to
forecast creation or selection. A fresh one-shot scientific admission,
external evidence, and durable pre-outcome custody remain required.

## Proper scoring

For voltage samples x_1,...,x_M and observed y, empirical CRPS is the
integral of (F_M(z)-1{y<=z})^2 over z. The i.i.d.-fair estimate uses distinct
member pairs:
    (sum_i |x_i-y|)/M - (sum_{i!=j}|x_i-x_j|)/(2 M (M-1)).
It estimates population CRPS under independent ensemble sampling. A point
mass (M=1) exactly reduces to absolute error and uses the same empirical
and fair score. At every sorted CDF gap, mismatch count k contributes
k^2/M^2 to the issued empirical Brier integral and k(k-1)/(M(M-1))
to the fair version. Nonnegative gap integration avoids cancellation
and quadratic pair expansion. No negative score clamp or probability
smoothing. Both scores have mV units. For integer spike count the CDF
integral equals the unnormalized ranked probability score (integer CRPS);
integer numerators and one final division preserve exact support, including
count zero. The old weighted API still supplies arbitrary weighted scores.

First-spike timing is scored by a discrete integrated Brier average over
all native ticks in the fixed window, with empty spike trains represented
by a no-event sentinel at stop. If a spike first occurs at tick i, its
event-by-tick CDF is 1 starting at i. The sentinel never becomes a spike
within the window. The same finite-member Brier correction is reported
alongside the empirical score. No-fire probability and no-fire Brier
explicitly score mass of empty paths. Count and first event do not alone
identify later spike timing, so the module separately scores fixed-bin
event occupancy Brier. This remains a marginal score, not joint trajectory
calibration or coincidence F1. Legacy F1/latency/RMS/support reports remain
mandatory separately under their original definitions.

Voltage also reports predictive mean bias, RMSE of predictive mean, root
expected squared error across member paths (computed from member-minus-
observation residuals before averaging, preserving exact identity), and central 50/80/95% interval
coverage and mean width. Quantile method: empirical inverse CDF nearest
rank ceil(M*p), with no interpolation; p pairs are (1/4,3/4),
(1/10,9/10), (1/40,39/40), inclusive endpoints. A point interval has
zero width. Coverage is descriptive for the fixed voltage grid, which must
be selected from command-only prospective support; widening a distribution
does not establish quality. A stochastic model does not get credit by
dropping candidate-specific spikes or choosing a favorable ensemble seed.
These scores do not substitute for the full native-grid deterministic
voltage gates. If prospective distribution scoring uses a fixed separate
voltage lattice, report its actual axis and retain original full-grid checks.

Reference: Gneiting and Raftery, Strictly Proper Scoring Rules, Prediction,
and Estimation (2007), https://doi.org/10.1198/016214506000001437.
Finite i.i.d. fair correction follows from unbiased pair/sample factorial
moments; it does not apply to arbitrary fixed weighted forecasts.

## Whole-sweep aggregation and limits

One window-level mean uses fixed voltage lattice or fixed event bins as
appropriate. Each sweep reports equal prespecified window means (voltage
only on declared nonempty voltage grids; event scores on all windows).
A descriptive aggregate requires the complete locked roster, globally
unique sweep keys, at least four sweeps per cell/condition and identical
window support in each repeat group. It weights sweeps equally within
condition, conditions equally within cell, and cells equally overall.
Paired comparisons bind both identical support and exact observation
content; candidate-minus-baseline rows remain one per sweep. This module
performs no bootstrap, p-values, inferential confidence or automatic
winning rule. Do not count ticks, windows, model paths, or pairwise repeat
pairs as independent held biological observations. Statistical independence
and a larger held cohort must be established separately.

Computational fail-closed limits (not biology): 256 members, 64 windows,
2,000,000 native ticks total per sweep, 4,000,000 forecast+observation
voltage values per sweep, 10,000 events per member/window, 1,000,000 total
event entries including observation per sweep, 1,024 sweeps and 16,000,000
aggregate voltage-axis entries. No truncation or automatic decimation.
Strict type/shape/finite/ordered axis checks; finite arithmetic or HOLD.
The caller must resource-preflight its actual frozen arrays and not infer
runtime or memory feasibility from these numerical ceilings.

## Manufactured tests and admission

All unit tests are constructed tuples; no acquisition, NWB, source raw,
simulator, stochastic draw or actual fit. Only manufactured fixtures may
self-pin expected forecast hash. Run the exact add-only module/tests through
ordinary independently reviewed CI or a separately authorized pure synthetic
root gate; no existing fit, held or consumed scope may be re-entered.
Prospective test command: python -m unittest tests.test_stochastic_predictive_scores
(or ordinary discovery if tests is not a package). No test was executed when
authoring this source packet. All biological and default-promotion status HOLD.
