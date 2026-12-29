# Native numerical qualification and TRAIN-only event evidence

## What was established

A fixed, previously exposed TRAIN command was evaluated with the
native continuous-event solver and two independent numerical reference
settings. All 24 method invocations finished; all eight fixed prediction
paths and all 16 whole-command numerical comparisons qualified. The
largest matched event-time difference against the numerical reference
was approximately 4.44e−8 ms. This establishes numerical agreement on
that command, not biological spike-time accuracy.

The subsequent event-only analysis used four complete repeats of the
same TRAIN command, with three predeclared evaluation windows. The
predictions and all candidate scales were locked before response
evaluation. All repeated-command gaps were preserved. No held-out
observations, raw voltage comparison, model promotion or independent
biological validation were included.

### Aggregate point prediction

| Event metric | Fixed native center | Historical 0.1-ms averaged-command center |
|---|---:|---:|
| Conditional first-event MAE (ms) | 31.5396 | 31.2225 |
| Spike-count MAE | 4.1667 | 4.1667 |
| Event-bearing-window F1 (5-ms match) | 0.35931 | 0.35630 |

The event-bearing strict count/latency/F1 criterion passed **0 of 8**
windows for the native fixed center; the four silent windows were
reproduced correctly. The 0.1-ms comparator changes both the stimulus
representation and numerical method, so the comparison is a combined
input-plus-numerical effect rather than an isolated integration-method
estimate. The improved numerical solver did not remove the substantial
first-event discrepancy. Conditional first-event error must not be
interpreted as a result that includes silent/missed first events;
the presence/count/F1 measures remain relevant.

### Aggregate probabilistic evidence

A trial-constant symmetric threshold law with standard deviation
1 mV was selected in all four leave-one-repeat-out TRAIN folds.
The branches remained fixed for the entire command, rather than
redrawn separately for individual windows.

| Descriptive TRAIN LOO score (lower is better) | Fixed center | Selected threshold mixture | Empirical other-three-repeat control |
|---|---:|---:|---:|
| Joint energy score | 0.006941786 | 0.006403623 | 0.000417033 |
| Count CRPS | 4.1667 | 3.5833 | 0.14815 |
| First-event integrated Brier score | 0.0070088 | 0.0067986 | 0.00040914 |

The mixture reduced the joint score by 7.75% relative to the point
center. It remains approximately 15.36 times worse than the empirical
peer control on that score. The empirical control uses the other
repetitions of the *same* command, so its strong performance is evidence
of reproducible within-command endpoint structure in this small TRAIN
group, not evidence of generalization to a different command or cell.
The comparison is descriptive; four correlated repeats are not an
independent population sample.

The fixed numeric model therefore has more than a discretization
problem on this command. Plausible explanations include an inaccurate
parameter center, missing stimulus-history-dependent excitability,
adaptation dynamics, initial state or a mismatch between the fitted
objective and event measurements. The aggregate results do not
identify any one of these as the cause. They justify testing a distinct
hypothesis rather than repeatedly varying a constant threshold on the
already exposed observations.

Voltage RMSE and the composite biological strict criterion are
**not evaluated** by this event-only analysis. Event-based mask
coverage is observability information, not waveform agreement.
No claim is made about unmeasured voltage accuracy, held-out performance
or biological fidelity.

## Next hypothesis: causal subthreshold-history threshold state

Test one additive, nested dynamic-threshold hypothesis against the
same calibrated AdEx baseline. A slowly relaxing state tracks signed
depolarization relative to the fixed pre-command baseline:

    dh/dt = ((V - V_baseline) - h) / tau_h
    VT_effective(t) = VT_center + trial_offset + kappa * h(t).

Here h is in mV, tau_h in ms, kappa is dimensionless, and h(0)=0
after a predeclared baseline/holding protocol. V_baseline and the
ordinary initial state must come from the permitted calibration data,
not future response outcomes. The existing current adaptation state,
cutoff/reset, spike increment, passive parameters and clipping law
remain unchanged for the first targeted comparison. h evolves
causally on both scored and unscored intervals, continuously through
spikes; there is no new instantaneous spike increment, per-window
restart, or inferred per-trial latent label. A positive gain raises
effective threshold following relative depolarization, and allows
recovery/lowering after relative hyperpolarization. This is a testable
phenomenological hypothesis, not a claim to reproduce a particular ion
channel.

Nesting is explicit: kappa=0 reduces to the existing static threshold
law and tau_h is then unidentifiable (one null candidate, not three).
Predeclare gains {0, 0.05, 0.10, 0.20}, and for nonzero gains time
constants {20, 100, 500} ms. These are experimental probe values,
not inferred biological ranges. Keep the historical ±1 mV equal-weight
trial-constant mixture fixed as the primary reference law in both
static and dynamic arms, so the new test isolates history-state
structure rather than reselecting variability. Compare the static
point and dynamic point as supplementary ablations. Do not combine
the gain search with another active-center/constant-variance search
on these exposed TRAIN observations.

This candidate can shift systematic event timing after different
conditioning histories while retaining a shared trajectory law per
trial. It cannot by itself explain arbitrary between-repeat variability;
the existing trial-level law remains a separate control. Dynamic VT
and the ordinary current adaptation state may be confounded. The
scientific claim requires a stimulus-history experiment that separates
them, not merely a lower fit error on one repeated waveform.

### New independent numerical qualification required

A variable threshold changes the transformed-coordinate equation:
if z=exp((VT_effective-V)/Delta), then dz/dt includes dVT_effective/dt
as well as dV/dt; the cutoff coordinate also changes. The fixed-VT
compiled solver is not automatically a valid variable-VT solver.
Use the original-V coupled ODE (V,w,h) as an independent high-accuracy
reference with explicit constant-current discontinuities, clipping,
threshold contact, exact reset and refractory handling. Review any
transformed candidate against this reference, including the derivative
term and moving cutoff, or retain an original-V candidate. Every
positive-duration update must be checked; h must not be frozen or
implicitly reset at event boundaries.

Before biological use, freeze independent fabricated input fixtures and
verify reference self-convergence and candidate/reference counts,
chronological event matching, first timing, voltage error, mask
coverage and exact native clock/order using the existing numerical
gates. Include independent h-state convergence on all physical samples
(a prospective numerical check of maximum absolute h error <=0.05 mV)
and explicit h continuity at a reset. No gate relaxations for
low-support masked high-frequency traces; record those as such.

## Prospective identifiability experiment

### Stage 1: fabricated, known-truth challenge only

Use a fresh exact native dt=0.02 ms, with predeclared generic toy
parameters C=150 pF, g=10 nS, EL=-70 mV, VT=-50 mV,
Delta=2 mV, reset=-60 mV, a=2 nS, tau_w=150 ms,
b=30 pA, cutoff=-20 mV, refractory=0, V0=EL and w0=h0=0.
These are artificial fixtures, not estimates for the observed cell.
No outcome-driven amplitude adjustment. Each command starts with
500 ms zero-current baseline, then conditioning, gap and probe,
then 200 ms recovery. Verify all input boundaries and epochs exactly.

Predeclared synthetic TRAIN commands: conditioning amplitudes
{-40,0,+60} pA for 200 ms, gaps {20,100,500} ms, and subsequent
constant probes {180,260} pA for 300 ms: 18 fixed combinations.
Add one paired equal-charge order control with two 100 ms
conditioning pulses +60/−60 pA versus −60/+60 pA, a 100 ms gap and
a 260 pA probe. The subthreshold conditioning control must genuinely
have no conditioning spikes in the known truth; if it does, report
the intended isolation failed rather than adjust the waveform.

Predeclare untouched synthetic validation commands with 500 ms
conditioning at the same three amplitudes, novel gaps {50,250} ms,
novel probes {210,300} pA and the same baseline/recovery: 12
combinations. Add a paired 300 ms ascending probe ramp 180→260 pA
after +60/−40 pA conditioning with a 250 ms gap; these waveforms are
untouched during parameter identification. Keep every combination,
including silent and unexpectedly firing cases, with explicit support.

Generate separate known truths with independent high-accuracy ODE
reference, and no actual response input:
1. Static threshold with no h contribution (null nested control).
2. Dynamic threshold with kappa=0.10 and tau_h=100 ms (fixed in-grid
   truth).
3. Competing ordinary-adaptation mismatch, e.g. tau_w=300 ms with h
   disabled, to test whether the dynamic candidate spuriously acts as
   a surrogate for current adaptation.

Each law has four fixed balanced synthetic replicate branch assignments
(-1,+1,-1,+1 mV) if trial variability is included. The scorer receives
only endpoints/trajectories, not branch labels. This gives a known
reference distribution without introducing arbitrary noise tuning.
For every candidate, record gain/time-constant profile and multiple
comparable minima rather than hide nonidentifiability. For the null,
a tie prefers kappa=0; if a nonzero gain is selected because of
numerical or objective defects, stop. For dynamic truth, require
recovering the known grid pair or an explicitly reported indistinguishable
parameter class, improvement over static on untouched validation
commands, and support across histories. In the competing adaptation
truth, compare also the independently known ordinary-adaptation truth
control. If the threshold candidate is indistinguishable or falsely
attributed, report nonidentifiability and do not promote a biological
mechanism. A proposed operational synthetic acceptance threshold is
>=10% lower joint score vs the matching static-law comparator for
dynamic truth on untouched commands, alongside event/numerical gates;
this is a predeclared engineering rule, not a universal biological
threshold.

### Stage 2: prospective, previously unexposed TRAIN data

First inventory public metadata and acquisition rights for recordings
with repeated conditioning/probe protocols, including subthreshold
conditioning, at least two probe strengths spanning near- and
suprathreshold firing, and varied conditioning/probe delays. The
available previously scored repeats cannot be reused as new evidence.
Use complete, unit-verified and QC-qualified recordings with at least
four identical-command repeats per supported condition and at least
three history conditions. If source protocols cannot support
identification, abstain rather than fabricate timing labels or use
incomparable protocols. Predeclare subthreshold- and spike-conditioning
contrast; retain observed conditioning spike status and actual
pre-probe voltage as separately measured covariates, not select
favorable responses after seeing results. This contrast helps isolate
voltage-history state from spike-triggered ordinary adaptation.

Derive the standard passive parameters and shared initial state from
separate permitted calibration TRAIN recordings. Freeze a single
prespecified active center per eligible cell using the same
TRAIN-only procedure for both arms, then evaluate the dynamic gain/time
grid on the dedicated identification commands without held-out
response access. No parameter changes based on the earlier exposed
four-repeat result. Use complete-command paired joint endpoint
scores, with censor-aware first-event IBS, endpoint Brier and
count CRPS as marginal diagnostics. Leave-one-command-out on TRAIN,
holding all its repeats together, is more informative for history
response than leave-one-repeat-out alone. Peer control remains a
repeatability comparator, not the deployment model.

Precommit group-level splits before response evaluation. Prefer a
donor-separated split, or explicitly cell-separated if donor metadata
is unavailable; never treat repeated sweeps of the same cell as
independent groups. A planning target is at least 25 independent
eligible groups, with a provisional 60/20/20 train/validation/test
partition only if the actual group balance supports it. These are
project design targets, not universal biological sample-size
requirements. If fewer groups qualify, label exploratory, no
independent population claim. Within-cell calibration followed by a
novel command is **within-cell generalization**, separately reported;
it is not generalization to an unseen cell or donor. Independent
cell/donor tests must freeze shared model parameters/priors and
explicitly separate any allowed prespecified non-outcome calibration
from outcome-bearing validation.

### Stage 3: guarded acceptance, then held-out evaluation

Freeze code, input history protocol definitions, roles, QC, native
numerical qualification, the selected model and calibration policy,
and metric aggregation before opening held-out responses. No change
to the historical event-bearing and silent criteria: presence match,
absolute count error <=max(2,0.2*observed count), chronological F1
>=0.5 at ±5 ms, conditional first-event error <=10 ms, and separately
required waveform RMSE<=5 mV with >=0.5 valid masked coverage for the
historical composite criterion. No waveform data or inadequate
coverage means this composite is not established. Preserve raw
conditional error denominators and misses; no informative-subset
rescue. If independent waveform evaluation is separately authorized,
compare native physical traces with fixed reset convention and
explicit support; event-only validation remains incomplete.

Predeclare a primary comparison of joint energy score against the
matching fixed static law on independent validation groups, with a
proposed >=10% relative improvement, no worsening of aggregate count MAE,
conditional timing MAE, F1, or silent/presence performance, and no
unexplained regression on the existing strict criteria. Require
independent group-level uncertainty reporting (e.g. paired
donor/cell-group bootstrap if sufficient groups) and disclose
candidate, baseline and empirical peer aggregates; do not compute
an independent uncertainty claim from repeated sweeps alone.
Final test remains untouched after selection. A failure or
nonidentifiability remains a failed or exploratory result; no further
parameter changes on that held-out set and no lowering of gates.
The current evidence supports this test, not a commitment to this
mechanism or a promotion.

Status: aggregate evidence and proposed design only. This report contains
no raw source data or held-out observations. The dynamic-threshold
experiment is not yet executed or validated.

