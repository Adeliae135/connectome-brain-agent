# Event-localized RK4: prospective synthetic numerical remedy

**Negative overall result. Synthetic only; no model/runtime change, no real
response read or calibration.** The prior variable-current synthetic
Euler stress (0.1/0.05/0.02 ms, 146/147/147 events and timing/voltage
nonconvergence) remains preserved unchanged. It was not reused to tune
this candidate. Previously disclosed human noise responses remain
training-only; original <=250-pA one-second long-square scope and
all deterministic criteria remain unchanged.

## Preregistered candidate and distinct fixtures

Reuse fixed six AdEx parameters, cutoff, adaptation/reset/increment from
additional_active.py blob bb6b15afc97e8516ae1d06f8b1acd501cce7a962
and normalized synthetic-only trial contract from
human_noise_variable_current_diagnostic.py blob
6367e4b705638a42772f8bbcaf806eb54a81b51a. Do not alter existing runtime or
call this solver on real data. One prospective independent remedy:
piecewise-constant native 0.02-ms absolute command, candidate fixed
0.01-ms continuous event-localized RK4 vs finer reference 0.005-ms
on the same native intervals and same causal initial state, adaptation
initial zero. The reference is finer, not analytic ground truth. There
is no parameter search, stochastic fit, or calibration.

RK4 stage evaluations beyond cutoff use cutoff only as a bracket
extension; not physical post-cutoff dynamics. On endpoint crossing,
bisect the fixed substep prefix (20 iterations), apply reset and b
at the located event, integrate the remainder with the same delivered
current. Reject an internal stage crossing with no endpoint bracket,
nonfinite state or ambiguous multiple crossing; never silently discard
an event. This conservative event-bracketing rule was fixed before
held-out synthetic fixture results. Stop on ambiguity, no repeat or
automatic tolerance change. Compare events in [0,H) and complete
common 0.1-ms voltage samples. The numerical check is equal nonzero
full event counts, max chronological corresponding event displacement
<=0.5 ms and full common-grid voltage RMSE <=0.5 mV. Both fixtures
must pass. Use all common voltage samples without predicted/observed
masks, a conservative comparison.

The two 19s fixtures were frozen before any held-out outcomes and are
distinct from the previous disclosed synthetic stress: deterministic
chopped chirp with quiet periods and later higher drive; modulated short
pulse bursts with independently chosen passive/active parameter vectors.
Exact fixture source SHA256
a39e74d0bb17f58bdfb13c038dc1fdf3a58a615bff55034eccbd84a6f0349f1c;
exact remedy source SHA256
18a5fe484a54e7be2f3653b397a6c3bf1fcacc3b3d654d0e88f48b291aa01c57.
The fixture module's dummy constant synthetic voltage is not a fitted
truth or biological measurement; the full comparison uses solver
voltage on both grids, not dummy observations.

## Actual execution

Four discoverable short unit tests passed on Dot CPU (0.249s):
short spiking event localization and convergence, subthreshold silence
not active qualification, real-origin/unregistered grid refusal, and
count-only/timing/voltage failures. One fixed held-out synthetic run
completed in 16.632s on own CPU; no further run or alternate remedy.

- Chopped chirp: both grids 64 events. Max ordered difference
  0.00127164363948 ms; full common-grid RMSE 0.119904128101 mV.
  Numerical gate PASS for this fixture.
- Modulated pulse bursts: solver abstained on
  unbracketed_event_prefix in about 0.293s. A provisional RK4 stage
  exceeded cutoff while its prefix endpoint did not bracket a crossing.
  That is an ambiguity of this numerical procedure, not evidence of
  biological firing. There are no complete candidate/reference
  event counts or voltage metrics for the aborted fixture.
- Overall: 1/2; **numerical qualification FAIL**. No tolerance changes,
  retries, post-result fixes, or actual human noise fitting. Keep the
  original variable-current negative receipt and existing long-square
  validation scope. These two synthetic outcomes are now disclosed;
  they cannot serve as fresh held-out evidence for a revised remedy.

## Reproduction

In a checkout containing the exact pinned source and the synthetic-only
modules, run the short tests through normal unittest discovery.
The historical one-shot held-out fixtures can be reproduced strictly
as a disclosed regression, not a new evaluation; use exact
frozen_fixture(name) for each FIXTURE_IDS entry, call localized_replay
once at .01 and .005 (both with the fixture's same parameters/passive),
then compare_substeps. Preserve ValueError as abstention rather than
changing the fixture or code; do not select only completed cases.
The accompanying machine-readable aggregate receipt records the
actual historical outcomes; reported wall times are environment-specific.

Next blocker: reliable event bracketing throughout rapid input changes,
not candidate parameter optimization. A new prospectively justified
scheme would require independent new synthetic stress fixtures and
review before any exposure of real training traces. No real calibration
is qualified by the present result.
