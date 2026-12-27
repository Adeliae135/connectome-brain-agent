# Prospective multi-protocol first-event training anchors

**Synthetic-only diagnostic; no fit, raw waveform access, acquisition,
biological validation or model change.** The recent L1 and separate
L3/L4 exploratory baselines remain disclosed results, not future heldouts.
The separately reported L5 recording had nonqualifying original long-square
stimuli and short/ramp recordings; no original long-square fit is attempted.
Do not use any already disclosed holdout for new tuning, alter the existing
long-square/scoring gates, or fetch a restricted source.

## Distinct purpose and existing reuse

A count-only 1 s step fit can lower training loss/count MAE without
reproducing first-event latency or voltage. First-event threshold and
pre-event adaptation may be constrained by diverse input trajectories;
this is a hypothesis to test prospectively, not a diagnosis of human
mechanisms or a noise floor. The prior fixed-1s prospective rheobase staged
and stochastic AdEx packets already specify threshold-before-reset
separation, training-only identification/eligibility, and event
distribution scoring. Do not repeat their optimizer search.

Current exact source pin: main eef49a2eb11fdabca0266f55d222aef3043a6a24,
tree 556c557c4e94000f1a1e49fa9e6ecbc4d4ddb776. Existing
additional_active.py implements the 0.1 ms current-step AdEx simulator,
original six bounds, event detector and fixed optimizer; retain its
original equation, cutoff and heldout comparison. Existing
first_event_forecast.py provides fixed-1s exact integrated Brier and
endpoint Brier. Prior review packets (not biological qualification):
stochastic AdEx head 3ce549da58a3cce5aa031250ba4f57fc7a87876a,
rheobase-staged head a22a53ce024779dd79c1f36937991d36df68f414.
The additive diagnostic only supports explicit variable-current
training anchors and a variable-horizon version of proper scores.
No new optimizer, no adaptation state fitted, no runtime defaults.

## A future source admission / lock before outcomes

1. Require newly pinned authorized human source identities and digests,
   provider license, complete paired current/voltage in verified
   physical units/native sample axis and separate protocol labels. Do not
   infer units, timing or protocol from file name or assume that labeled
   Long Square passes the existing one-second waveform gate. Reject
   manual-QC unknown for claims of strict independent validation; any
   permitted such work remains exploratory. Keep source provenance private.
2. Original passive gate on the same cell remains mandatory to proceed
   to positive active fit. If no eligible negative long-square pulses,
   abstain from that existing fit. A separate subthreshold short-pulse
   charge/recovery passive-identification study may be preregistered as a
   different endpoint, but may not substitute another layer's parameters
   or assert original passive gate pass. Do not use L5's nonqualifying
   long-square records as qualified. Its small number of ramp sweeps is
   below this prospective repeat-support requirement if considered alone.
3. Original one-second long-square current grouping, fixed train/heldout
   split, QC, eligibility, count, event, voltage and improvement gates
   remain unchanged. Short-square and ramp are additional training-only
   waveform anchors; preserve exact native waveform/timing/duration and
   full, predeclared response horizon. All repetitions of an exact native
   command stay in one private group; reject an identical waveform with
   conflicting protocol label or role. Long-square train/holdout role comes
   from its existing locked stimulus split, never reassign it in response
   to data. Lock sweep identities and distinct-cell/source group crosswalk;
   the synthetic waveform digest alone is not a real source identity,
   independent donor proof, or authorization boundary.
4. Require at least four complete technically accepted repeats per exact
   anchor command group; both short-square and ramp each require at least
   one unanimously silent and one unanimously firing separate training
   group. Mixed-repeat groups retain their empirical outcomes. Missing,
   incomplete, QC-failed or unverified identities must abstain; do not
   count missing/truncated responses as silent. A synthetic helper checks
   group repeat support and rejects long-square outcomes in the anchor
   stage. Actual source repeat identity and uniqueness need a separately
   reviewed adapter.
5. For short pulses, condition on actual amplitude, pulse duration and
   delivered charge with explicit full post-step observation horizon.
   For ramps, measure first-event current on the actual delivered current
   trajectory and record ramp slope/shape. Do not call a ramp onset
   current or a short-pulse charge an equilibrium rheobase. Align source
   sample times and stimulus/response origin. A piecewise-constant
   current average on the original 0.1-ms grid conserves integrated charge
   but not peak or nonlinear response fidelity; before any real source
   fit, require documented pulse-edge alignment or independently frozen
   smaller-dt convergence. Nonintegral/unsupported alignment abstains.

## First-event/adaptation training-side diagnostic (not a fit)

Hold C/gL/EL frozen by original eligible training procedure and initial
state by a predeclared causal rule (zero adaptation, not future response).
Integrate exact unchanged AdEx Euler current equation with each verified
delivered current bin, stopping/latching at first cutoff. Before the first
event, reset and spike-triggered increment b cannot affect the trajectory;
voltage-dependent adaptation a/tau_w can. A future stage 1 can use only
short/ramp training anchors with the existing prospective rheobase staged
presence + censor + pre-first voltage loss, freezing VT/Delta/a/tau_w.
Use only pre-step conditioned inputs, no response-dependent truncation or
predicted-dependent voltage mask. Do not open the original long-square
heldout. If no defensible feasible candidate, stop rather than reweight,
reselect the data, or search additional variants. For stage 2 (separate
future review), use only original long-square training to constrain reset/b
and full trace, exact first-event parity with frozen stage 1; no stage 1
reopening and no change in heldout criteria. This diagnostic implements
neither stage optimizer nor a real waveform reader.

## Probability endpoint and original deterministic endpoint

For a complete protocol-specific fixed horizon H and equiprobable complete
ensemble trajectories (cap 128), None denotes right-censored no event;
an event exactly at H differs from silence by endpoint Brier, even though
its integrated CDF difference at a single point has zero time measure.
Require each count coherently zero iff silent. Score time-normalized exact
integral over event-time knots of Brier loss on [0,H], any-event Brier,
and count CRPS = mean |N-y| - 0.5 mean pairwise |N-N'|. Reject incomplete
outcomes, false silence, nonfinite or out-of-horizon times. Score repeats
within exact waveform group, then groups/protocol/cell equally; never pool
different waveform/horizon outcomes as if identical. Stochastic noise or
seed domains remain separately pinned in the existing prospective
stochastic packet. For future evaluation, keep deterministic point and
fixed empirical group comparators, score even missed events, preserve
abstentions, and require independently prespecified qualification on new
sources. A zero-loss/all-silent baseline cannot establish active improvement.

**The original deterministic 1-s endpoint is untouched:** count error
<=max(2,20% actual), first spike error<=10 ms or both silent, chronological
+/-5 ms event F1>=0.5, subthreshold voltage RMSE<=5 mV and coverage>=0.5,
>=10% count MAE gain against both default AdEx and frozen-passive LIF,
no candidate bound hit. The separate proper-score endpoint cannot replace
those gates or be used to promote a model. No test outcomes selected,
reused or optimized here.

## Actual synthetic verification

Eleven deterministic unit tests passed on Dot CPU in-memory (2.425 s):
explicit unit/charge preservation; nonintegral grid/invalid source refusal;
identity repeat/group role collision and training-only support; exact
constant-current first-event parity with pinned full simulator; reset/b
invariance and pre-first adaptation sensitivity on synthetic ramp; causal
stimulus sampling just before event; fixed-1s prior IBS and endpoint Brier
parity and variable-horizon Brier/CRPS; horizon event vs silence, incomplete
or incoherent count rejection. In 54 constant-step synthetic combinations
(9 parameter vectors x 6 current levels), 24 spiking and 30 silent,
zero first-event mismatches. Illustrative synthetic ramp changed first
latency 599.5 to 884.4 ms under fixed different pre-event adaptation
parameters; this is sensitivity, not identifiability or a biological
result. No real recording, no candidate fit, no simulated heldout of any
real subject, no raw publication or GitHub mutation. The helper explicitly
rejects any real-source origin even if caller claims verified source.
