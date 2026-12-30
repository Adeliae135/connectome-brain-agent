# Ordinary AdEx conditional analytic segment integrals

## Scope

This is a small, disabled **fixed-observation arithmetic candidate**, not a
forward voltage or spike solver, a complete residual/Jacobian implementation,
a source adapter, a parameter fit, or a biological validation result. The
helper is private proposal code. Its underscore-prefixed numerical functions
accept typed finite interval values, but do not authenticate observations,
cell identity, chronology, roles, cutoff events, or a parameter-dependent
initialization map. There is no data reader or model runner.
`RELEASE_ENABLED=False` and `execute_actual()` refuses unconditionally.
Do not expose these helpers as a real-data API or use them to load or evaluate
human recordings. Any future source-specific adoption requires independent
review of those prerequisites and all existing numerical and biological gates.

The ordinary conditional model convention is taken from the unchanged
`data/empirical/human_patchseq/observed_trajectory_identifiability.py`
(Git blob `2781f33ee257f481c2528375dadede8ea42df4a0`). That module is not
imported by this candidate. Its full history/kappa/tau_h Jacobian, strict
clip differentiability checks and component-wise 8/16-point quadrature
convergence criteria are not replaced.

## Ordinary conditional integral and sensitivities

On a continuous interval of fixed duration L>0, prescribe linear
V(t)=v0+dv*t/L, where dv=v1-v0 and x0=v0-EL. The ordinary model at kappa=0
is

    tau * dw/dt = a * (V-EL) - w.

Define u=L/tau, e=exp(-u), F=1-e, A=F/u, B=1-A, C=1/2-B/u.
Solving the forced adaptation filter and integrating the result gives

    w_end = e*w0 + a*(x0*F + dv*B)
    W = integral(w dt) = L*(w0*A + a*x0*B + a*dv*C).

All voltage endpoints, duration and event times are fixed in this
conditional calculation, not predictions. Carry the incoming sensitivity
state wa0=dw0/da, wt0=dw0/dtau and wb0=dw0/db in its physical units.
Set DA=tau*dA/dtau=A-e, DC=tau*dC/dtau=(DA-B)/u, and
e_tau=u*e/tau. Then

    wa_end = e*wa0 + x0*F + dv*B
    wb_end = e*wb0
    wt_end = e*wt0 + (w0-a*x0)*e_tau - a*dv*DA/tau

    Wa = L*(wa0*A + x0*B + dv*C)
    Wb = L*wb0*A
    Wt = L*(wt0*A + (w0-a*x0)*DA/tau + a*dv*DC/tau).

W has units pA*ms; Wa, Wt and Wb are derivatives with respect to a in nS,
tau in ms, and b in pA. They are conditional derivatives, not event-time
sensitivities. The conditional integrated balance residual is

    R = Cm*(v1-v0) + integral(g*(V-EL)-I) dt - E + W.

The adaptation terms enter with positive sign. At a known reset boundary,
finish the continuous interval, then apply w+=b and wb+=1 once, while wa
and wt remain unchanged. This is the algebra for a fixed event time and b
independent of a and tau; a voltage discontinuity must not be integrated
as a continuous increment. The helper does not detect or validate events,
reset ownership, initial conditions, or complete history.

For ordinary kappa=0, E=g*Delta*integral(exp(clip(z,-50,20))) dt, with
z=(V-VT)/Delta linear. Use ascending z occupation fractions, split at
-50 and +20, and evaluate each constant plateau separately. For interior
[z_l,z_h], its mean exponential is

    exp(z_h) * [-expm1(-(z_h-z_l))/(z_h-z_l)].

This form avoids cancellation of nearly equal exponentials; traversal
direction does not change E. A constant z uses its clamped exponent. A
constant z exactly on a clipping boundary has a defined fixed-parameter
integral here, but does not establish differentiability of #611's full
history-sensitive objective. The helper does not evaluate derivatives
with respect to VT, Delta, kappa, or moving observed event times.

## Conditioning and limits

For small positive u, direct subtraction in B=1-A and C=1/2-B/u loses
precision. The candidate computes F with expm1 and uses a fixed 18-term
alternating series for u<=0.125:

    B_k = (-1)^(k+1) * u^k / (k+1)!
    C_k = (-1)^(k+1) * u^k / (k+2)!     (k=1,...,18)
    DA = sum(k*B_k)
    DC = sum(-k*C_k).

The leading terms are B~u/2, C~u/6, DA~u/2, DC~-u/6. For tau tending to
infinity **at fixed finite positive L**, fixed bounded endpoints and
incoming state/sensitivities, adaptation changes vanish to leading order:
w_end is approximately w0, W approximately L*w0, and the integral
derivatives similarly retain their incoming-state contributions. Any
parameter dependence of that initial state must be supplied and justified;
it is not inferred from the fixed observation.

For u large, e tends to zero, F tends to one, A~1/u,
B~1-1/u, C~1/2-1/u+1/u^2, DA~1/u and
DC~-1/u+2/u^2. Let x1=x0+dv. For tau tending to zero **at fixed finite
positive L**, fixed endpoints/a and bounded incoming states, the adaptation
state tends to a*x1, W tends to a*L*(x0+dv/2), Wa tends to
L*(x0+dv/2), Wb tends to zero, and Wt tends to w0-a*x1.

These absolute limits must not be generalized to every way of making u
large. In particular at fixed positive tau, fixed endpoints and bounded
incoming states as L tends to infinity, the retained transients are

    W  = a*L*(x0+dv/2) + tau*(w0-a*x1) + a*dv*tau^2/L + exp-small terms
    Wa = L*(x0+dv/2) + tau*(wa0-x1) + dv*tau^2/L + exp-small terms
    Wb tends to tau*wb0
    Wt tends to w0-a*x1+tau*wt0.

W/L and Wa/L, rather than the absolute integrals, approach the linear
observation bulk averages in the general large-u expansion with bounded
parameters. The source formulas are unchanged; this explicitly limits
the interpretation of the fast-relaxation asymptote.

The series and fsum reduce cancellation but do not establish rigorous
error bounds over all finite inputs. The fixed case comparisons do not
prove behavior at every branch transition, very near clipping crossings,
unequal voltages whose computed z values nearly coincide, extreme
subnormal u, or underflowed products. A finite zero can be a numerically
lost positive value. Intermediate multiplication overflow/underflow,
nearly cancelling signed terms, loss of event increments at extreme
states, and rounding of clip occupation fractions need independently
defined bounded-domain verification. Unrepresentable scales, identical
computed z from distinct endpoint voltages and many nonfinite results
refuse; exceptions remain failures. The source is not a global error
certificate or a new scientific threshold.

## Manufactured fixture and observed result

The test file contains exactly one unittest method,
`Tests.test_frozen_ordinary_analytic_identities`, with eight predetermined
segment case comparisons: small-u, both-clips, both-clips-reversed,
large-u, tiny-u-tau-sensitivity, constant-clip-boundary, before-reset and
after-reset; followed by domain/disabled-entry assertions. No observations,
voltages or events are solved here. The linear voltage paths and reset
times are manufactured inputs. A Decimal oracle at precision 120 from
exact binary64 inputs calculates endpoint expressions and the independent
integrated balance identities

    W  = a*integral(V-EL) dt - tau*(w_end-w0)
    Wa = integral(V-EL) dt - tau*(wa_end-wa0)
    Wb = -tau*(wb_end-wb0)
    Wt = -(w_end-w0) - tau*(wt_end-wt0).

The oracle integrates E separately using time-domain exponential
antiderivatives split at Decimal clip crossings. The comparison threshold
is absolute floor plus 3e-12 times the reference magnitude (floor 2e-28
for E, Wt and wt_end; 2e-13 for the remaining quantities), fixed before
results. The oracle shares the mathematical differential model but does
not use the candidate's A/B/C integral expression.

The original isolated first run used Python 3.12.16 and the standard
library only: **1/1 unittest method passed, all eight case comparisons
passed, no skip**. It was not a repository CI run and was not repeated
during independent source review or packaging. The both-clips fixture
returned exactly equal binary64 exponential integrals in both traversal
directions; its deliberately exaggerated value is not a physiological
measurement. The comparisons span u about 3.5e-13 to 1.3e6, not a proof
of all representable values. The reset comparison verifies the provided
boundary/state algebra, not event detection. The quantities tested have
different physical units and must not be aggregated as a biological
voltage or timing error.

The prior, distinct fixed chunk-boundary experiment remains a 0/1
failure at the unchanged completed-window quadrature check; its oracle
comparison was never reached. This analytic fixture does not reclassify,
repair or repeat that failure. No new model, source data, actual-current
forward integration, timing/speed benchmark, or human parameter
estimation was performed. At most, the closed-form candidate avoids
quadrature evaluations for this narrower arithmetic mechanism; there is
no measured fitter speedup or full #611 equivalence.

## Portable fixture execution (not run during packaging)

The initial standalone test imported its colocated helper and was verified
in the historical first run described above (test Git blob
`c25e16b0f5972960520338e000357e8d43b4f918`). That original receipt is
retained. The portability-only revision changes exactly one import to
`from data.empirical.human_patchseq import ordinary_analytic_integral_candidate as c`
to match standard repository-root collection. The candidate and every
manufactured fixture, comparator, assertion, test name and constant remain
unchanged. The revised test has not been rerun during packaging.

Reconstruct the three files in their proposed repository-relative locations,
under a verified project tree (candidate in data/empirical/human_patchseq,
test in tests, this document in docs). From the repository root, the
fixture-only standard-library command is

    PYTHONPATH=. python -B -m unittest discover -s tests -p 'test_ordinary_analytic_integral_candidate.py' -v

The repository already puts its project root on the import path. No nested
PYTHONPATH, global import path editing, conftest change, workflow change,
loader, or actual-data entry point is needed. These package initializers
are empty, implicit-namespace only, or docstring-only on the verified
base. This source-only check is not an observed import or CI result.
The prospective integration still requires standard CI to actually collect
and pass exactly one additional unittest method, without skip or impact
on existing tests; its eight case comparisons are not eight collected
tests. The original historical first-run 1/1 is not evidence of this
revised repository collection.

This is a reproduction instruction, not a new execution configuration or
authorization for real observations.

## Unresolved release requirements

Actual use is blocked pending an independently verified authorized
TRAIN-only source, exact raw observation semantics/units/role/chronology
and parameter-dependent initialization, complete reset/continuous history
and boundary ownership, prospectively justified covariance, bounded
whole-horizon resource and stability proof, and the original full frozen
independent numerical and biological prediction gates. The existing
#611 limit of 16,384 segments, strict clipping and quadrature criteria
remain unchanged; a 1,401,000-native-sample real source is not admitted
by this small helper. No held response access and no model promotion
are authorized by this artifact.
