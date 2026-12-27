# Prospective stochastic AdEx candidate: near-onset and suprathreshold separation

**Status: synthetic/analytic feasibility only; no acquired or opened human
recordings, no biological result, no model promotion.** Repository baseline:
`ef04a39374f75e9b80d2a98638fe8ff6b1197c69`.

## Why this experiment is different

The pinned [000142 experiment](HUMAN_000142_PROSPECTIVE.md) fitted passive
properties in three of five cells but failed the active heldout criteria.
The [count distribution experiment](HUMAN_L1_COUNT_DISTRIBUTION_EVALUATION.md)
improved any-event Brier from 1 to 0.0625 in its one comparable repeated level,
but count CRPS increased from 3 to 3.5625. Another heldout count distribution
on 000142 showed the same disagreement between binary and count metrics.
The [repeat diagnostic](HUMAN_L1_REPEAT_VARIABILITY.md) observed a mean
absolute 22.152 ms first-event difference across 20 nominal both-fired
pairs. Those pairs overlap and are conditional on firing. Initial voltage
was not identical in most pairs; the one exact reduced-input pair was
silent in both trials. Neither this statistic nor repeat F1 establishes
a biological noise floor or a causal intrinsic stochastic mechanism.

[Holding balance](HUMAN_HOLDING_INITIALIZATION.md) and
[near-rheobase weighting](HUMAN_RHEOBASE_WEIGHTED.md) changed initialization
and added a fixed fourfold training objective weight at the bracket ends,
respectively. Both still missed all five spike-bearing heldout sweeps.
Coarse onset brackets did not identify the true onset. The later four-cell
Allen frozen-noise pilot did not qualify under the unchanged deterministic
gates; training-only event-edit, dual adaptation, count guards and threshold
history changes likewise failed to qualify. The existing
[Allen metadata protocol](ALLEN_HUMAN_NOISE_PROTOCOL.md) has missing
sweep-specific QC. The [first-event protocol](HUMAN_L1_FIRST_EVENT_PROTOCOL.md)
already provides training-only interpolated empirical CDF, point reference,
nearest-command control and censored proper scores. No previously exposed
response is to be refitted or scored as a new independent test.

The distinct hypothesis is a bounded **temporally varying phenomenological
current perturbation** around the unchanged AdEx, tested only after
measurement and nuisance-state variation are characterized on repeated
inputs. No attempt to infer a molecular cause, intrinsic versus external
noise, or improve a disclosed holdout merely by increasing stochasticity.
Additive white current drive divided by capacitance is mathematically
equivalent to additive white voltage diffusion; jointly fitting both
magnitudes would be nonidentifying.

## Source gate and locked current groups

A candidate human cohort must be separate, immutable, licensed, source-ID
and content-hash nonoverlapping with prior studies, with confirmed paired
native current/voltage and complete protocol/QC. There is no eligible
recording available to this experiment now; no source request, replacement,
or new download is made. An exact repeat means the same physical, native
normalized current waveform, units, sample axis, hold/command timing and
complete 1,000 ms square family, verified by canonical waveform hash; it
does not imply identical unmeasured biological state or donor independence.
Require >=3 distinct negative levels and >=12 distinct positive levels
(<=250 pA) with >=4 exact complete repeats per level. More repetitions
are required for noise estimation below. Zero/invalid commands never
qualify. Retain all failures. No selection based on waveform outcomes
outside the authorized training group.

Freeze a split from input-only metadata before looking at positive responses.
Sort negative amplitudes, with the middle level held for passive validation
and all others train. Sort positive amplitudes; endpoints train; other
zero-based ranks mod 4 = 1 validation, 2 test, else train. All repetitions
of a level stay together. Lock source and sweep identities. A training-only
API rejects incomplete or missing observations, nontraining identities,
duplicates and inconsistent count/first-event pairs. Do not inspect
validation/test prestimulus voltage to initialize an unseen forecast;
measured command current is exogenous, but starting voltage/adaptation
and uncertainty estimates come from training. The existing deterministic
benchmark remains evaluated on its own prescribed inputs/gates.

Training responses define an empirical near-onset bracket: the first
unanimously firing training level with its immediately adjacent lower
unanimously silent training level, separated by <=10 pA. Near-onset
validation/test groups lie strictly within this bracket. Suprathreshold
groups are >=20 pA above its upper endpoint and lie between two unanimously
firing training levels. Both strata need a validation and a test level;
otherwise abstain, without reassigning groups. This is not a true rheobase
measurement. A training-only f-I guard requires mean predicted counts
within max(2,20% of observed group mean), lower bracket firing
probability <=0.2 and unanimously firing training groups at/above upper
bracket >=0.8. Reject models if observed or predicted mean-count decrease
between successive training levels exceeds max(1,20% of lower-level
observed count); this is a limited eligibility assumption for this
hypothesis, not a universal biological f-I property. Preserve the full
original per-sweep deterministic acceptance separately.

## Candidate and confound controls

Fit the original deterministic six-parameter voltage-aware AdEx only
to the locked training responses, using the existing passive fit, active
bounds, seed/search and loss, no new optimization of base parameters
for this hypothesis. Its equations use mV, pA, pF, nS and ms, forward
Euler dt=0.1 ms; threshold cutoff -20 mV, reset and spike-adaptation use
the frozen base model. Reuse its zero-state and known historical
holding-balanced variants as deterministic controls. Before fitting
noise, measure training-only prestimulus voltage/holding dispersion,
calibrated current-command uncertainty, and plausible initial adaptation
or deterministic parameter/state sensitivities. A static nuisance
ensemble samples those training-pinned offsets (V0, held DC, w0) with
specified covariance and bounds, without changing them per heldout
observation. A Gaussian diagonal-nuisance synthetic fixture exists in
the reproducer; real nuisance distribution/correlation must be justified
and frozen before use. Missing independent instrument-noise calibration
or unidentified initial-state ranges blocks a causal/noise qualification.

Only add one current state eta at fixed 5 ms time constant, with a
prospective stationary SD grid {0,1,2,4,8,16} pA. At time k, eta_k adds
to the input current, then an exact OU update advances noise:
eta_(k+1) = rho eta_k + sigma sqrt(1-rho^2) Z_k,
rho = exp(-dt/5 ms), independent standard normal Z. Initialize eta_0
from its stationary distribution. Voltage update uses dt*eta_k/C; do
not apply another sqrt(dt) to colored current in the Euler current term.
An additive white-current SDE sigma_I dW/C and white-voltage SDE
sigma_V dW are equivalent when sigma_V=sigma_I/C; never treat their
fitted magnitudes as separate evidence. A fixed 0.05 ms convergence
diagnostic is permitted before data access, not a post-holdout retune.

A process-noise candidate must be distinguishable, within the tested
model class, from calibrated static offsets and temporally white
diffusion. Use at least three distinct complete training levels with
>=8 exact repeats each and stable subthreshold response segments
(predeclared samples/epochs, no spikes within those segments by
training-only QC), and an independent instrument measurement-covariance
calibration of matching bandwidth/units. Estimate full repeated residual
covariance on a fixed native-aligned lattice preserving 5 ms lags
(e.g. 1 ms samples over fixed 100-160, 400-460, 700-760 ms epochs);
do not treat samples or overlapping windows as independent recordings.
Generate fixed covariance templates from linearization of the same
frozen AdEx trajectory on each such group, including static V0, DC,
adaptation initial state, permitted deterministic parameter/other model
sensitivities, a unit stationary OU current, and white process
diffusion. Project orthogonal to the nuisance sensitivity span (SVD
relative cutoff 1e-10, >=4 remaining dimensions). Verify temporal
structure on independent training-repeat resamples, not just total
variance. Compare projected empirical covariance with calibrated
measurement covariance at scale multipliers 0.8,1,1.2, plus a freely
scaled nonnegative white-process template. Choose a unique interior
positive OU grid amplitude minimizing Frobenius residual; require
>=20% lower residual than both null/static and white alternatives.
Require the same amplitude and qualification across >=3 training
levels/leave-repeat-out folds, and predeclared validation (without
retuning). Ties, bounds, unresolvable projected modes or a zero-error
control reject the added process. A linear-passive analytic covariance
fixture verifies this algorithm, not the full human nonlinear
sensitivity/measurement calibration pipeline. If alternative models
produce equivalent covariance, abstain. Even a qualified process does
not establish biological versus recording noise origin.

Freeze one candidate before validation and all forecasts before any
test response. Use 64 equiprobable complete simulated trajectories
per query (hard cap 128); PCG64 seed from unambiguous hash of phase,
cell, query identity and domain. Separate train/validation/test and
static/OU seeds; deliberate common streams across paired candidate/control
variations within a phase/query maintain comparability. Never seed
from outcome. Conditional full event trajectories determine count,
first latency and presence, not independently sampled marginals.
Report voltage trajectories and original deterministic event/voltage
metrics separately using existing native spike detector and observed-only
mask; the standalone prototype does not yet export real voltage traces
or integrate a raw reader.

## Prospective scoring and decision

Compare candidate with deterministic point AdEx, measured static
nuisance ensemble, white-process comparator, and nearest or bracketed
training empirical joint count/first-event forecast. No controls may
use any test outcome or reuse another test repeat. Exact first-event
CDF integrated Brier (IBS) over [0,1000 ms], count CRPS
E|X-y|-0.5E|X-X'|, and any-event Brier are primary proper scores;
silent complete trials contribute censor-tail probability; no-spike
and a spike exactly at horizon differ in endpoint presence score.
Truncated or invalid observations are missing failures, not silence.
Mean-count absolute error and exact event F1 are separate descriptive
metrics. Average repeats within level, levels within stratum/cell,
then cells equally; overlapping time bins are not independent trials.

Predeclare at least three scorable independent files, each providing
both strata and validation/test support; require near-onset observed
spiking and silence in at least two files each, and suprathreshold
spiking in all scorable files with count variation at least two.
Require candidate IBS and CRPS each >=10% lower than all nonzero
comparators separately for both strata on validation and sealed test,
no individual cell worse than any comparator on these scores and
presence Brier no worse. Perfect comparator/inadequate support means
no superiority claim. Require the original voltage mask RMSE <=5 mV
and >=50% support in addition to proper scores, and retain the
existing exact deterministic count, <=10 ms first latency, event
F1 >=0.5 within 5 ms, and voltage/coverage gates. A stochastic forecast
pass is a separate research endpoint, not deterministic biological
reproduction or model promotion. No test-based parameter adjustment.

## Current reproducibility and limitations

Companion `human_stochastic_candidate.py` implements input-only split,
training bracket/strata and f-I guards, exact coherent count/first-event
scores, seed-domain separation, explicit OU stepping, synthetic
deterministic AdEx parity, and projected linear-subthreshold covariance
qualification. Six synthetic/analytic test groups passed on the Dot
CPU (Python 3.12.16, NumPy 2.3.5). No external data were accessed,
no human candidate was fitted, no waveform-derived metric improved,
and the full human instrument/nuisance covariance, nonlinear sensitivity,
white-process forecast, complete-voltage path and actual raw QC
integration remain conditional future work. Run:
```sh
python human_stochastic_candidate.py
```
The tests are not evidence that the OU model better reproduces a human
neuron. Preserve all prior negative results and do not promote unless
a genuinely disjoint prospective source satisfies all relevant gates.
