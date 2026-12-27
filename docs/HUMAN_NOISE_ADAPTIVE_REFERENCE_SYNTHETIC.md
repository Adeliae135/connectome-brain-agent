# Independent adaptive event reference: one-second synthetic numerical result

**Limited positive numerical result, not a 19-second or human fitting
qualification.** The prior 19s variable-current Euler negative result and
event-localized RK4 1/2-fixture negative result remain unchanged. This
reference does not change the original one-second long-square model,
runtime, eligibility, thresholds or validation criteria. There was no
real-source read, parameter fitting, heldout human evaluation or model
promotion. Previously disclosed human noise remains training-only.

## Independently sealed source and method

The one fixed, independent one-second rapid-pulse synthetic fixture was
sealed by a different agent before solver implementation: exact 1416
bytes SHA256 e9c46ea324c6d15279ff85865f37182cb6d2dd0ecbc6751844a6b7a381fc679d.
No biological waveforms or identifiers. Exact 50,000 native 0.02-ms bins,
absolute baseline and ordered half-open current segments; fixed in-bound
six active parameters, passive values, initial voltage and w=0. The
candidate developer did not see it until solver and six development unit
tests were finalized and their hashes sent to the independent custodian.
Verify fixture bytes before parsing and again after the one fixed run.
The exact fixture is saved separately; do not substitute another if
silent or unsuccessful. The observed dummy constant synthetic voltage
in normalization is not a measured or fitted target.

Prior source pins: original additional_active.py blob
bb6b15afc97e8516ae1d06f8b1acd501cce7a962; synthetic variable-current
contract blob 6367e4b705638a42772f8bbcaf806eb54a81b51a; prior negative
event-localized RK4 solver blob 456ea22ac5efa0a76fdd89054f857c650cca2ddd.
The new method is an independent numerical reference implementation
relative to the original Euler/RK4 solver, using SciPy 1.18.1 DOP853,
not a rigorous interval enclosure. The candidate and finer profiles
share the same adaptive algorithm and implementation.

Integrate the same continuous unreset AdEx ODE with piecewise-constant
absolute current separately per known native interval. Use the same
clipped exponential and original cutoff/reset/adaptation increment;
unlike the negative RK4 bracket extension, do not clamp extrapolated
stage voltage to cutoff. Register terminal upward event V-cutoff,
direction +1; locate the root with solver dense interpolation, reset
and increment adaptation, then integrate residual native interval.
Piecewise-current edges are never smoothed or crossed by one solver
call. Fixed profiles:
- candidate rtol 1e-8, absolute tolerances 1e-9 mV/1e-8 pA, max step
  0.01 ms;
- finer rtol 1e-10, absolute tolerances 1e-11 mV/1e-10 pA, max step
  0.005 ms.

Freeze both profiles prior to data inspection. Require finite successful
solver states and relative native time axes; check accepted endpoints
and dense quarter/mid/three-quarter accepted-step samples for undetected
above-cutoff voltage or unresolved non-upward states within .01 mV of
cutoff. Require upward event derivative >1e-6 mV/ms, event root
residual <=1e-7 mV, positive progress >1e-10 ms, no ambiguous event
boundary or more than two events per native interval. Abort on any
failure or shared 240s/15M RHS work budget, no retry. These finite
sampling guards reduce ambiguity but **cannot prove** every crossing
is bracketed; a genuine validated interval method remains conceptual
future work, not qualified numerical infrastructure here.

Use half-open [0,1000ms) event times, common exact .1-ms left-edge
voltage samples across entire horizon. Compare all common samples,
no candidate-dependent spike masking. Equal nonzero complete counts,
maximum ordered event displacement <=0.5 ms and full common-grid
voltage RMSE <=0.5 mV are unchanged numerical pass criteria. A silent
fixture, incomplete reference or any ambiguity is an abstention;
no fixture replacement, parameter tuning or threshold change.

## Actual results

Six discoverable development unit tests passed (0.138s): short 1ms
native-bin event localization/reset and no-event control, wrong
source/role/horizon/profile rejection, deadline/RHS guard, non-upward
near-cutoff ambiguity rejection, and equal-count/timing/full-voltage
checks. The 1ms unit tests patch only fixture length locally; the
production run enforces the sealed one-second horizon without patching
thresholds or solver profiles. No unit test opened the independent
fixture.

One independent one-second synthetic run completed on own Dot CPU:
- Candidate and finer both 19 detected events.
- Max corresponding ordered event displacement
  7.83273890192504e-10 ms.
- Full common-grid voltage RMSE 5.360059633454101e-09 mV.
- Candidate 1,619,923 and finer 3,131,686 RHS calls (4,751,609 total);
  elapsed 59.595652409s, below fixed limits.
- No ambiguity/abstention. The exact fixture digest reverified after run.

**This one independent short synthetic numerical gate passed.** The
very small numerical differences are agreement between two finite
adaptive numerical profiles, not physiological precision or a mathematical
crossing proof. One fixture is inadequate to establish general
solver robustness, 19s convergence, true multi-repeat human fitting or
model promotion. No new data fitting or further variant search followed.
The independent fixture is now disclosed and may be reproduced as a
regression, never fresh heldout evidence for a revised algorithm.

Cost is a substantive unresolved constraint: this 1s reference consumed
59.6s wall time. A simple linear extrapolation (NOT a measured 19s run)
would exceed the existing 240s/15M-work budget by a wide margin.
A full-length numerical reference and bounded multi-candidate training
implementation require an independently reviewed efficiency strategy
and new prespecified synthetic fixtures before any human calibration.
The previously disclosed 19s failures remain negative.

## Historical reproduction

Use the exact synthetic normalization module and the immutable fixture
JSON. Verify its byte length and SHA256 before reading; initialize
the 50,000 current bins from absolute_initial_current_pA, apply each
ordered non-overlapping [start,end) segment by assignment (not addition),
and use initial_voltage_mV for a constant dummy synthetic voltage vector.
Pass the fixture's passive and active vectors with explicit pA/mV,
native .02-ms axes, zero offsets, conversion 1, synthetic training-only
origin and the fixed holding current. Verify initial_adaptation_pA==0.
Invoke adaptive_replay once per fixed CANDIDATE/FINER using a shared
WorkBudget, then compare_adaptive; preserve any failure as abstention.
Reverify fixture hash; match historical result except wall time may vary.
This is regression reproduction only, not a new independent test.
