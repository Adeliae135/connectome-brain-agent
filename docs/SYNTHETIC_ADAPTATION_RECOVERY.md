# Synthetic one- versus two-timescale recovery diagnostic

This bounded numerical exercise evaluates a **fabricated observable post-event
decay proxy**. It is independent of prior actual-current packets and the
short-pulse support arithmetic. No human trace, stimulus recording, held
response, firing trajectory, actual fit, solver, or biological validation
gate is read or modified. It does not authorize fit recovery, candidate
adoption or another experimental run.

## Controlled mechanism and protocol

For a known externally prescribed event sequence, the toy observable is

    y(t) = sum_k b_k sum_{e <= t} exp(-(t-e)/tau_k) + epsilon(t).

The states begin at zero independently for each train; a positive jump at
each event adds to a continuous decay state, with no reset between pulses.
The generator advances the state through the event times and then decays to
each readout time. The fitter instead constructs the columns by direct sums
of exponentials. The fabricated state has units pA and time is in ms. It is
not a measurement of a physiological current or a simulated membrane
voltage; the event times are given, not predicted.

Frozen rich protocols:

| Role | Event times, ms | Readout ages after final event, ms |
| --- | --- | --- |
| TRAIN | (0), (0,12,24), (0,40,80) | 2,8,20,60,180 |
| independent pattern evaluation | (0), (0,18,36), (0,64,128) | 4,12,35,95,250 |

The deliberately narrow protocol uses only an isolated event at zero.
TRAIN ages are 1–5, 2–6 and 3–7 ms for three independent protocols;
evaluation ages are 8–12, 9–13 and 10–14 ms. Every protocol has five readout
points, each with four independently perturbed Gaussian observations;
the exact sample means are used. Training and evaluation protocols have
equal weight within role. Each role has 15 means, not 60 independent
devices. The narrow protocol omits multiple-event history and long recovery,
so its difference from the rich protocol does not isolate only one factor.

The cases, grid and numerical checks were fixed before any suite result.
Mechanisms: distinct (12 ms/30 pA and 120 ms/18 pA), singleton
(50 ms/48 pA), equal-scale split (50 ms/30 pA and 50 ms/18 pA),
close pair (50 ms/30 pA and 80 ms/18 pA), and zero signal. Each listed
case uses seeds 19, 73, 211 and 997 with independently initialized
evaluation stream seed + 1,000,000. Noise standard deviations are 0,
0.5 or 8 pA. Gaussian noise is known, iid and artificial.

## Training fit and evidence checks

* One-component and two-component models have nonnegative jump amplitudes.
  Both use the same fixed grid of time constants: 8, 12, 20, 32, 50, 80, 120,
  200 and 320 ms. Exactly nine singles and 36 distinct ordered-increasing
  pairs are considered. A pair includes its two single-component boundary
  optima and zero. The interior two-variable normal-equation solution is
  considered only when feasible. Minimum training MSE determines each
  fit, including the fixed tie ordering. There is no evaluation search.
* Profile every pair within the training optimum plus
  max(1e-12, sigma_sq/4) pA². Check that every member of this finite profile
  has two positive amplitudes; ordered tau ratio at least 3; normalized
  Gram cross-column cosine no greater than 0.98; at least 0.1 share of
  summed component response norms for each component. Also require a
  unique grid pair in the profile. The norms are defined on the training
  design and are not synaptic energy or a physical contribution fraction.
* Freeze the training decisions and evaluation predictions before generating
  the independent observations. A toy distinct-two-scale signature also
  requires at least 20% independent prediction MSE reduction and absolute MSE
  reduction above max(1e-12, sigma_sq/4) pA². The absolute floor prevents
  meaningless relative reductions between machine-roundoff-level residuals.
  If baseline MSE is zero, relative reduction is undefined.
* The alternative label is **no supported two-scale signature in toy**,
  not "one timescale proven." Model disagreement, collinearity, insufficient
  contribution, noise or multiple plausible grid pairs can all cause this
  label. A finite grid profile is not a statistical confidence interval
  and a fixed noise-margin calculation is not a statistical significance test.

## One completed declared synthetic run

Python 3.12.16, standard library only; 10 unit tests passed. The suite ran once
and all 40 records were retained. Four seeds are repeated deterministic
identical outcomes in exact cases, not four independent biological samples.

| Case | Distinct signature, seeds / 4 | Main result |
| --- | ---: | --- |
| Rich separated, exact | 4 | Exact 12/120 ms, 30/18 pA; eval single RMSE 5.2013 pA, two-scale below 1e-10 pA |
| Rich separated, sigma 0.5 | 4 | All 12/120 ms; eval RMSE 5.1099–5.2093 to 0.2572–0.3297 pA |
| Rich separated, sigma 8 | 0 | 11–16 plausible pairs; some predictive gains, no unique identification |
| Rich singleton, exact | 0 | Equivalent collapsed fits |
| Rich singleton, sigma 0.5 | 0 | 8 plausible pairs, collapsed members |
| Rich equal-scale split, exact | 0 | Collapse to singleton |
| Rich close pair, exact | 0 | Correct grid pair but tau ratio 1.6 and column cosine 0.9918 |
| Rich null, sigma 0.5 | 0 | All 36 grid pairs plausible |
| Narrow separated, exact | 0 | Correct pair and near-perfect error, but cosine 0.9926 |
| Narrow separated, sigma 0.5 | 0 | 18–20 plausible pairs; two seeds worsen independent MSE |

The exact control shows that curve fitting and distinguishing a mechanism are
different questions. Narrow readouts can fit perfectly on the favorable grid
yet supply nearly collinear columns. High noise leaves many similarly good
pairs even when a two-term forecast outperforms a one-term forecast. The rich
low-noise case gives evidence only for this known model family, with true
constants exactly on the candidate grid. This does not show that the real
neuron obeys these mechanisms.

## Reproduce

    python -m unittest discover -s tests -p test_synthetic_adaptation_recovery.py

The suite is finite and generated in memory, without file access, third-party
packages, downloads, measured hardware performance or repository runtime
integration. The diagnostic accepts only a predeclared case identifier and
one of four exact integer seeds. No trace-loading interface exists. The
complete structured result from `run_suite()` reports each case and seed's
parameters, train and evaluation errors, profile, conditioning, and checks.

## Limits and next scientific question

The target is far easier than fitting human voltage and spike times (the
adaptation proxy is directly observable here, with known event history,
known zero initial state and known synthetic noise). Real experiments may
have unknown baseline/leak, latent state, voltage-history dependence,
noise correlation, uncertain event timing and unmodeled channel dynamics;
nonnegative sums of exponentials need not identify a particular channel.
Off-grid parameters and misspecified noise are not tested. The toy thresholds
are engineering screens and intentionally conservative, not biological
criteria or new admission requirements. It is reasonable to consider
predeclared short, intermediate and long recovery probes with independent
repeat groups when evaluating identifiability, but a separate authorized,
prospective protocol and independent numerical qualification would be needed.
