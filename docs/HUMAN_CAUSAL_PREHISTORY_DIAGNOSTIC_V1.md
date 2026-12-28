# Prospective causal pre-step adaptation initialization

**Synthetic-only analytic/state-estimation tests; no real data access,
actual training or solver/model change.** Previously disclosed L4 joint
objective training improved unconstrained loss but had zero eligible
count/presence/coverage-guarded coarse candidates; all five L4 high
holdout responses remain untouched. Aggregates do not establish the
cause of residuals or their per-group/repeat assignment. This
hypothesis tests omitted causal prehistory in state initialization,
not another weight search or attribution of failure.

## Distinct mechanism and controls

The original AdEx replay starts with w=0 and causal initial membrane
voltage from final 5ms pre-window median. Existing instantaneous
holding_balance sets w0 to current balance under pre-step measured
voltage/holding. Retain both fixed controls; do not rename the
instantaneous steady-holding formula as a new mechanism. The new
estimator uses time-resolved measured PRE-step V(t) and delivered
absolute I(t) to infer an adaptation state from membrane charge balance
and original adaptation ODE, with fixed candidate/default active
parameters and frozen passive values. It introduces no additional
free post-step response-fitted parameter. Prior threshold-history,
count-guarded and two-timescale/stochastic timing candidate
investigations had negative training/validation evidence; do not
repeat them or retune their disclosed heldouts. This is a new causal
initial-state hypothesis, not proof it explains the L4 failure.

Public original pins: additional_active.py
bb6b15afc97e8516ae1d06f8b1acd501cce7a962; calibrate_passive.py
92c35afd6c0e1615ff292fc6d16420a5cdc79872. Same six active parameter
bounds, clipped exponent, gL/C/EL and adaptation a/tau_w; no threshold
fitted or changed. The prototype computes an estimate only, does
not execute a post-onset solver or optimizer.

## Fixed protocol, units and causality

For eventual separately approved real adapter, freeze exact source
authorization/role lock and original quiet-baseline waveform quality;
never pass real signals into this synthetic-only module. At native
50kHz (0.02ms), use final 4,996 PRE-onset samples, times
-99.92,-99.90,...,-0.02 ms. They span 4,995 complete intervals
(99.9ms) and five fixed 999-interval windows (19.98ms each), selected
from original required >=100ms quiet holding history, never from
post-onset response. No onset sample at t=0 or future voltage read.
Explicit units V/Volts/mV and A/Amps/pA, positive verified scale and
zero offset; relative time axis exact with 1e-9ms numerical tolerance.
Complete contiguous arrays, finite and subthreshold throughout,
quiet absolute delivered current within original 1pA holding tolerance,
original <=2mV baseline-drift check. No invented offsets or timing;
refuse future/gaps/nonfinite/unsupported unit/unstable/baseline
spikes. Original causal initial voltage must equal final 250 native
pre-sample median; retain it unchanged. This is approximate state
initialization, not measured hidden-state truth. Revalidate typed
objects so manually constructed inputs cannot bypass checks.

The final interval from -0.02 to 0ms uses last pre-onset voltage
held constant to propagate adaptation; not a new measured sample.
Current is absolute delivered pA (do not add holding twice).
Use fixed passive and in-bound active parameters, no response-driven
parameter selection. Verified quiet pre-window may be too short
relative to tau_w (original upper bound 400ms); weak or inconsistent
state inference must abstain.

## Analytic derivation

With time u=0 at start of selected prehistory, adaptation satisfies
tau_w dw/du=a(V-EL)-w. For known measured V driving it, write
w(u)=A(u)w_start+h(u), A(u)=exp(-u/tau_w), h(0)=0. For linear
between-sample adaptation drive f0=a(V0-EL), f1=a(V1-EL), q=dt/tau,
om=1-exp(-q), the exact step is

  w_next = w + om*(f0-w) + (f1-f0)*c1
  c1 = 1 - om/q

and its integrated charge over the interval is

  integral w = w*dt + (f0-w)*dt*c1 + (f1-f0)*tau*c2
  c2 = q/2 - c1.

Use expm1 for om and fixed small-q series for c1/c2; avoid cancellation
when tau exceeds native interval by large factors. Pre-step membrane
drive F(V,I)=-gL(V-EL)+gL*Delta*exp(clip((V-VT)/Delta))+I.
On fixed window j with endpoints a_j,b_j, define observed charge

  R_j = integral F - C*(V(b_j)-V(a_j)) - integral h
  A_j = tau*exp(-a_j/tau)*(1-exp(-(b_j-a_j)/tau)).

Use fixed trapezoidal F(V) term and piecewise-constant actual current
for the native intervals; h charge is exact under piecewise-linear
observed V. Units pA*ms=pF*mV. Integrated membrane balance implies
R_j=A_j*w_start, subject to quadrature error, measurement noise and
model mismatch. Estimate w_start by ordinary one-scalar analytic
least squares on first four fixed prehistory windows ONLY; compute
state at onset by propagating h and exponential basis through final
preinterval. No post-onset spike or voltage used to choose w_start.

Fifth prehistory window is a causal consistency check, not a
physiological response heldout. Require basis information ratio
sqrt(sum A_j^2)/window_ms >=0.1 (j first four) and nondegenerate
finite denominator; fifth-window balance absolute residual
<=5 pA and leave-one-first-four-window predicted onset-state spread
<=5 pA. The 5pA residual/spread tolerances are prospective conservative
engineering diagnostics, not biological or original validation
thresholds. Report prior instantaneous balance, zero control, state
sensitivity exp(-T/tau), training balance error and closure residual;
do not clamp inconsistent estimate or use post-step response to fix
it. Causal estimator may remain unidentifiable in noisy source.

## Actual synthetic results

Seven discoverable tests passed0.048s on own Dot CPU: constant
analytic steady state agrees with instantaneous holding balance;
independent analytic varying-history recurrence and final preinterval;
small-step high-precision Decimal update/integral; explicit SI units;
wrong axis/units/gap/length/nonfinite/real/heldout/future refusal;
holding/subthreshold/drift checks and typed future-object rejection;
adversarial inconsistent last prehistory window abstention.

Constant synthetic expected w0=.400000000000006pA, estimated
.400000000000006pA, prior instantaneous balance .400000000000005pA,
closure residual ~5.56e-16pA. Varying synthetic known linear
history expected w0=.576659452389166pA, estimated
.576659452389146pA; recovered start state .800000000000003pA,
prior instantaneous balance .541536934396007pA, closure
~1.76e-14pA and leave-one spread ~1.78e-15pA. Synthetic current
in this fixture satisfies the specified membrane quadrature by
analytic construction; not a biological or measurement comparison.
An adversarial last-window voltage drift within original baseline
median check while current held fixed produced residual
22.6041358273pA, exceeding 5pA, and no state estimate. Preserve
abstention; no adjustment after result. No actual waveform read.

## Prospective training-only diagnostic, not approved real fit

Only if root separately authorizes exact local TRAIN history and
reviewed actual-origin adapter, compare zero w0, existing instantaneous
holding balance and new causal w0 on the same fixed default active
parameters and frozen same-cell passive values. No candidate search,
no changes to training weights/threshold or model class. Use all
predeclared L4 negative/low and high TRAIN anchors as appropriate
for calibration only; keep all five high HOLDOUT and old heldouts
untouched. Causal prewindow estimator sees pre-onset samples only;
score post-step training responses solely after fixed state estimates
and comparators. Preserve any missing/unidentifiable training group,
no cherry-pick. Predeclare nonvacuous exact firing presence/count
guard and >=10% level-balanced count MAE gain over BOTH zero and
instantaneous balance, with no worse F1/conditional first error
and observed-only voltage RMSE/coverage; no model candidate
qualification unless all original hard training checks too.
A failed consistency/group or training check stops, no reweighting
or alternate initialization variant. Any future holdout must remain
separately approved after a genuinely feasible training candidate.
No claims of independent population validation, no model promotion,
and the existing original <=250 pA and all other gates unchanged.
