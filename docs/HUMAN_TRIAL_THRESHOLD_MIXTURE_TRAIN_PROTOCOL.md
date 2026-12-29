# Trial-constant threshold mixture: first-event and count TRAIN experiment

**New model hypothesis; exploratory, not a biological result.** The exposed
Allen adult-human L2 ordinal-1 Noise1 recurrence in #585 cannot generally
explain divergent repeated outcomes with a common input and deterministic
state. A latent threshold is one possible mechanism, not a measured source of
variability. #547 tested two different hidden dendritic initial states on
fabricated inputs; #523/#524 interpolate observed first-event distributions
without changing neuronal dynamics. This experiment does neither. Do not rerun
the failed Brownian-diffusion guard or the ordinal-2 deterministic search.

## Freeze before observations

On one entire identical command, draw a *single* additive threshold offset
with probability 1/2 at each of −sigma and +sigma. This is a two-atom prior,
not Gaussian quadrature or fitted per-repeat labels. The offset enters the
AdEx exponential term in every delivered bin, including unscored gaps. It
does not change the −20 mV event cutoff, reset, other active parameters,
passive constants or initial state. At sigma=0 there is exactly one original
deterministic trajectory. Evaluate all of 0, 0.5, 1 and 2 mV, hence seven
paths; no clipping or partial bank when bounds would be exceeded. Reusing
one branch across all epochs imposes a falsifiable *joint* distribution.

Candidate inputs are frozen compact AdEx parameters, a complete absolute
current waveform in pA, initial state, aligned binning, and native scored windows,
never future responses. Explicit Euler and parameter bounds follow
`additional_active.py` (blob `bb6b15afc97e8516ae1d06f8b1acd501cce7a962`).
The absolute input is piecewise constant on solver bins. Its event after bin k
has absolute time (k+1)*dt. Consistent with the exact previously used Noise1
scoring code, select events by native (50 kHz) indices [a,b): include iff
a*0.02 <= absolute_ms < b*0.02; first latency is absolute_ms − a*0.02.
This includes an onset spike at latency zero and excludes an exact end spike.
Do not replace absolute floating-point comparisons with integer division or
subtract solver indices before multiplying. An unscored gap is simulated and
may spike/reset/adapt. The candidate accepts the original .1 ms replay and
the native .02 ms control grid. No waveform is fetched or decoded here.

For each epoch embed (event presence, first latency/horizon, n/(1+n)); for
silence use (0,1,0). A genuine spike at a window onset remains distinct
from silence; an exact end event is not assigned to this window. Concatenate all epochs' features for each complete repeat. For each
sigma score whole trajectories with the multivariate energy score
E[d(X,y)] − E[d(X,X')]/2; d is Euclidean distance divided by sqrt(dimension).
The bounded count transform deliberately de-emphasizes high counts and is
not a substitute for count-MAE or count-CRPS. This score tests temporal
joint structure; it does not score every event or voltage. Select the lowest
mean across all complete TRAIN repeats; on an exact tie select smaller sigma.
Do not label each observed repeat by its best simulated branch. Keep all
options, counts, and point and distributional controls visible.

## Fabricated controls (no source access)

Predeclare a three-epoch .1-ms fixture: from −65 mV and w0=0,
(c,g,EL)=(50,3,−65), (VT,Delta,reset,a,tau,b)=(−50,2,−65,2,100,20).
Deliver 150 ms of 75 pA, 70 ms of 0, 160 ms of 120 pA, 80 ms of 0,
then 130 ms of 95 pA. Score the three nonzero windows, not the gaps.
Use four fabricated repeats, with each of the ±1 mV truth trajectories
appearing twice. Compare against four identical deterministic controls.
Predeclare recovery of 1 mV for the mixed fixture **if identifiable** and
0 for the deterministic fixture. This known-law fixture tests fitting
mechanics only: it cannot demonstrate a better human fit. Report all four
losses even if the test fails, and do not redesign the fixture to make it pass.

Independent square-current equation and pinned-implementation consistency,
variable-command first-event agreement, exact native half-open boundaries,
scoring/edge cases, chronological
coupling, validation and source segregation are separate tests. Real-data
numerical convergence is **not** an inference from these synthetic tests.

## Actual human admission and limits (not executed by this protocol)

1. Target only the four previously exposed, exactly matching Noise1 TRAIN
   repeats, all three previously locked active epochs of #585 **ordinal 1**.
   Use the already-calibrated, passive-TRAIN-only c/g/EL and original fixed
   default active center (not the bound-touched #585 selected diagnostic).
   Freeze the exact original initialization, explicit SI units/offsets,
   holding/current convention, sample timebase, group membership and edge
   convention; require they match the named reference. If the center,
   starting state, full command or reference recurrence is not reconstructible
   exactly from verified records, abstain, do not approximate. Do not mix
   ordinals, donors, 1 s/2 s square protocols or distinct seeds.
2. A separate reviewed adapter must verify the original-file/split manifest
   against approved private hashes; native exact command identity, sampling,
   recording completeness, electrode identity, units, causal initial state,
   detector and QC for all four TRAIN repeats; and timestamp/window alignment.
   Use a **TRAIN-only** command/response or per-sweep allowlisted export.
   Never open any Noise2 or other negative/heldout voltage. Anonymous counts
   and aggregate scores in #574/#585 are not substitute traces or timestamps.
   The string `role="TRAIN"` is an API assertion, not source authorization.
3. Freeze all four scales and controls before opening outcomes. At minimum:
   zero-shift original AdEx, original passive LIF, and empirical training
   distribution. Compare these on paired leave-one-repeat-out TRAIN folds;
   select a model scale using only the three non-test repeats of each fold,
   keep the single-command/whole-repeat joint path (do not split epochs), and
   build the empirical control only from those same three. These are
   *descriptive TRAIN* folds because these responses were previously seen;
   they cannot count as independent validation. Report separately the
   four-repeat exploratory fit. A frozen forward pass needs no outcomes;
   the four-repeat fitter itself is not a fold adapter.
4. Predeclare/report per-repeat first-event IBS and any-event Brier plus
   count-CRPS using the #558 proper scorer (blob
   `17e6875d37fb41af3b078994a8342aac9563f9e6`), separate absolute counts,
   silent/missed/false events, conditional and censored first latency,
   and all original strict count, 5 ms event match, 10 ms first, masked
   voltage/coverage and nonbound gates for the **unchanged point comparator**.
   A stochastic result is not a deterministic pass, and choosing the
   best path for each repeat would be leakage. If the current locked active
   window convention differs from this module (including impulses exactly
   on boundaries), abstain; no retroactive relabeling. The exact prior TRAIN
   scalar/epoch source was inspected privately using its existing freeze pin;
   the synthetic private parity witness must remain separate from source data.
5. One CPU thread only; physical RSS <=128 MiB and CPU/wall <=120 s for
   each admitted run, no download/GPU/new source. First require bit/declared
   event-and-voltage parity of the zero-shift member with the *actual*
   trusted TRAIN comparator and qualification of all seven trajectories
   against native/finer timing by the existing numerical gates, including
   full waveform event identity, F1, first timing, voltage and coverage.
   The ordinary fitter emits first/count only; an independent audited
   comparator must use the optional streaming member observer to verify
   full voltage/event trajectories and coverage. No raw-trace export or
   unbounded storage of seven traces is required or authorized. If native command exceeds the
   code window, byte/memory, duration or numerical budget, use no downsample
   or widened tolerances to manufacture a pass. If no suitable artifact, or
   if safety/resource/solver admission fails, report the blocker.
6. Record upfront sample/group counts and pins, environment and all outcomes.
   Do not retry this grid with new endpoints or shift amplitudes after viewing
   outcomes. Do not assign an eligibility rate from numerical agreement,
   an energy-score improvement alone, or a nonzero selected sigma.
   Independent source, frozen forecasts, unchanged historical strict failures,
   and review remain necessary for any claim beyond exploratory TRAIN.
