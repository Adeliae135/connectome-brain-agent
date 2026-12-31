# Ordinary AdEx local equilibrium-instability marker

## Purpose and status

This is a disabled mathematical candidate for **diagnosing** the
threshold–adaptation tradeoff and re-expressing a proposed ordinary
AdEx threshold in current units. It is neither a voltage solver nor
an estimator of biological rheobase, a fitting procedure, an actual
observation interface, or a new acceptance criterion. It does not
perform a spike, held-out read, parameter search, or biological
validation. The source and fixture below are frozen but have **not
been executed**. No result is claimed before independent review and
a real test run.

Pinned base: main merge of #646,
`4cb642b3b854703aeb7c7517910d570d0a85c99f`. The ordinary continuous
equation follows the unchanged Euler RHS in
`data/empirical/human_patchseq/additional_active.py` (blob
`bb6b15afc97e8516ae1d06f8b1acd501cce7a962`) and the zero-history
specialization of `observed_trajectory_identifiability.py` (blob
`2781f33ee257f481c2528375dadede8ea42df4a0`). The latter is an
observed-path conditional diagnostic, not a forward solve. #646's
ordinary analytic segment-integral helper (blob
`ebf65e14743aec12dd278d9e83a6c6d7e88ec5e4`) evaluates fixed
VT/Delta intervals and adaptation sensitivities, not this stationary
problem. None of those files is imported or changed.

Why this question matters: historical onset-level weighting (#398,
`docs/HUMAN_RHEOBASE_WEIGHTED.md`, blob
`22bb2be0f89c65e250bc6f41a030c5ca37fa5e9e`) improved voltage in
some cases while all five previously disclosed spike-bearing
comparisons were still missed. An observed amplitude bracket does
not identify dynamical onset. The separate off-grid synthetic
diagnostic (#547, `docs/HUMAN_FITTING_MECHANISTIC_DIAGNOSTIC.md`, blob
`f3f034f6684b9f165f7bcea4ee3802b5275c99d0`) showed that finite
parameter search can fail even for a realizable model. Existing
actual-current numerical admission (26/30 strict comparisons),
previous actual loss improvements and conditional projection failures
remain exactly as recorded and unqualified. Neither this proposal
nor historical data imply that a static equilibrium marker explains
any particular human miss.

## Derivation: continuous stationary branch

Ordinary AdEx between events, with constant **absolute** current I
(including a holding current, not just nominal step amplitude):

    C V' = -g*(V-EL) + g*Delta*exp(clip(z,-50,20)) - w + I
    tau w' = a*(V-EL) - w
    z = (V-VT)/Delta.

Here C in pF, g and a in nS, V and Delta in mV, tau in ms, and I
and w in pA. Assume finite C,g,Delta,tau>0 and a>=0, no history
threshold term (kappa=0), no reset in the local stationary segment.
At equilibrium,

    w_eq(V) = a*(V-EL)
    I_eq(V) = (g+a)*(V-EL) - g*Delta*exp(clip(z,-50,20)).

For -50<z<20 define the slope variable s = g*(exp(z)-1)
in nS. The exact continuous-time linearization about the equilibrium,
in coordinates (V,w), is

    J = [[s/C, -1/C], [a/tau, -1/tau]]
    T = trace(J) = s/C - 1/tau
    D = det(J) = (a-s)/(C*tau)
    dI_eq/dV = a-s.

A two-dimensional real continuous linearization is strictly stable
when T<0 and D>0. In either strict clipping plateau the exponential
derivative is zero, so the derivative variable entering J is -g
rather than g*(exp(clip(z))-1). Consequently T<0 and D>0 on the
strict low clipping plateau. At the upper/lower clipping kinks the
derivative is not generally defined, and there is no justification
for treating plateau and interior derivatives as interchangeable.

On the increasing, unclipped continuation from sufficiently low
voltage, s is strictly increasing in V. The first potential
local-linear boundary (if reached before the upper clipping kink
and event cutoff) is therefore

    s_star = min(a,C/tau)
    z_star = log(1+s_star/g)
    V_star = VT + Delta*z_star
    I_star = (g+a)*(V_star-EL) - Delta*(g+s_star).

If a*tau<C, the determinant reaches zero first, with T<0 and
dI_eq/dV=0. This is the stationary I-V fold in the unclipped
branch (its second derivative is negative). If a*tau>C, T reaches
zero first, with D>0 and positive stationary I-V slope. The
linearized eigenvalues are imaginary ±i*sqrt(D) there; a
nonlinear Hopf bifurcation or a periodic orbit would require further
conditions and is not asserted. The equality a*tau=C gives T=D=0
and a double-zero eigenvalue; no nonlinear unfolding or unique
bifurcation type is inferred. These are the three reported marker
kinds. Even when a=0, the determinant-zero marker at z=0 is
well-defined under the still-continuous domain.

Below the marker on the accessible interior low branch both
conditions hold; after the first boundary at least one ceases to
hold. This is a statement about the **local** stationary branch
as voltage varies; it is not a solver for reaching an equilibrium
from the recorded initial state. Cutoff/reset can intervene first.
In the trace-first case the unclipped stationary branch has a
different analytic fold after losing local stability, but that fold
is physically on the continued branch only if reached before the
upper clipping kink and event cutoff. Equating the extrapolated
stationary maximum with the first linear boundary would miss that
distinction. No later fold is returned by this helper.

## Conditional current coordinate for VT

At fixed C,g,EL,Delta,a,tau, the marker is affine in VT:

    dI_star/dVT = g+a
    VT = EL + (I_star + Delta*(g+s_star))/(g+a) - Delta*z_star.

That is useful as a conditional proposal coordinate: a fixed offset
of ±1 mV to VT translates a valid local marker by ±(g+a) pA,
provided both shifted markers remain strictly in the supported
domain. This does not predict the same shift in observed first
spike probability, latency, number of spikes, or repeat-to-repeat
variation. The coordinate exposes a correlation between adaptation
and threshold without assuming adaptation amplitude or time
constant can be identified from a current step. In particular a
single I_star value does not identify C, Delta, a, tau, or VT;
many parameter combinations can give one marker, with distinct
local eigenvalues and transient responses. b does not enter the
continuous equilibrium but influences successive post-reset states.
w0 and the actual nonstationary holding history can change the
spiking response despite this same stationary current.

For future proposal generation only: an independently admitted
TRAIN-only current protocol with sustained and transient responses
could motivate a fixed absolute-current target design in which
different admissible (a,tau,Delta) combinations are compared at
matched I_star coordinates. Inversion recovers VT for each, which
must still belong to the existing frozen VT range and preserve all
other parameter bounds. Unsupported marker, out-of-box VT, or
unknown holding/current identity is explicitly reported; no forced
projection, no clipping to an active bound, and no inferred
threshold from disclosed held outcomes. The actual operational
test would allocate the same prospectively fixed number of complete
candidate evaluations to the unchanged raw-parameter baseline and
to a separately frozen matched-marker proposal design, keep the
same initialization, current chronology, training loss and numerical
and biological gates, and compare complete event count/order,
first timing, event matching, voltage/coverage and independent
validation before any promotion. The marker itself never filters
a scientific success or supplies an observed current bracket;
it must not disqualify a full physical forward solution merely
because the static diagnostic abstains.

Simply uniformly transforming exactly the same VT bound interval per
fixed nonlinear tuple and sampling the same fractional positions
gives the **same** candidate distribution. That is not an
optimization improvement. The useful distinction would be independently
designed *matched absolute-current marker* proposals across nonlinear
tuples versus the baseline, to test if the numerical objective is
better conditioned in practice. That comparison, its grid/current
targets and run budget are not yet admitted or executed. To falsify
the intended benefit, report if equal-budget TRAIN objective and
first-event accuracy do not improve without failures on unchanged
gates. An improved proposal must still satisfy the separate forward
and held-out acceptance, including all failures, denominator and
event-ownership requirements.

## Explicit domain and arithmetic limits

Source returns the marker only strictly before the upper clipping
kink and before voltage cutoff. The lower kink is never the
candidate boundary since z_star>=0. Clipping or cutoff first, or
within a conservative 2^-40 dimensionless arithmetic guard of
them, is an abstention. That guard is merely the manufactured
helper's restricted smooth-domain convention; it does not change
physical cutoff, clip bounds, any original numerical tolerance,
or any biological eligibility. It is not a certified global
libm error bound. There is no substitution of a different model,
no extension over an above-cutoff region, and no simulated event.

Use exactly represented finite binary64 scalars; booleans,
nonrepresentable integers, nonfinite values, invalid parameter
domains, overflow or loss of nonzero values in declared scalar
conversions refuse. Fraction arithmetic compares a*tau to C
exactly (avoiding a spurious equality from rounded multiplication),
forms rational s_star, current, trace and determinant from the
binary64 inputs and the rounded log1p exponent, and computes the
linear inverse. Use log1p to avoid loss of the small ratio.

**Returned-voltage rounding guard (prospective independent-review
revision).** The intended exponent z_star and intended rational
voltage vf=VT+Delta*z_star can be inside the smooth domain while
the rounded binary64 returned voltage vr has a materially
different exponent. After the existing strict cutoff test on vr,
compute zr=(Fraction(vr)-Fraction(VT))/Fraction(Delta) exactly
from the returned and input binary64 scalars. Require zr strictly
inside (-50+2^-40,20-2^-40), strictly below the exact cutoff
exponent by 2^-40, and |zr-z_star| <= 2^-40. The last quantity
is an exact bound on the representation displacement from the
computed rounded-log coordinate, not an error bound on the
true mathematical logarithm. Failure explicitly abstains before
returning a purported local marker. The previous 2^-40 guard
at the intended upper kink and cutoff remains unchanged.

The independent static review identified the counterexample
C=1e8, g=1, EL=VT=2^53, Delta=.09, a=1e6, tau=1,
cutoff=VT+4. The intended z_star is about 13.8155 and the
intended voltage increment about 1.2434 mV, but the binary64
voltage rounds to VT+2, implying zr about 22.2222. Merely being
below cutoff would allow a returned plateau point to represent an
interior equilibrium. The revision requires refusal, and a separate
frozen case with Delta=.2 gives rounded increment 2, interior
zr about 10 and large exponent displacement, which must also
refuse. These are explicitly adversarial mathematical scalars with
no claim of physiological inputs or run results.

The source's exponent, current, trace and determinant still
correspond to the intended coordinate (vf and s_star), not an
exact recomputation of the continuous equation at vr. The inverse
re-evaluates its rounded threshold with the same returned-domain
guards, then returns that threshold and achieved marker plus
the difference between the returned binary64 marker current and
target. Neither this difference nor the displacement guard
guarantees absolute current residual or derivative accuracy at
vr, or provides a scientific tolerance. Numerical rounding of
the logarithm, its ratio, and returned voltage/current leaves
possible errors; cancellation, amplification by conductance or
other scale, and true-coordinate uncertainty are not globally
certified. Fraction arithmetic is a fixed number of rational
operations here (bit costs depend on representable inputs), not
a measured implementation speed claim.

The boundary described is for a continuous ODE. Euler/discrete-time
stability can have other step-size-dependent limits; neither this
candidate nor the algebra relaxes the prior refinement and
independent-reference comparisons. The use of kappa=0 means it
does not directly characterize the dynamic-threshold/history or
other augmented state models. No finite-duration spiking-onset or
rheobase estimate follows unless separately justified by the
protocol, initialization, noise law and simulation. Global
attractors, coexistence, transient excitability, stable or unstable
cycles, and stochastic passage can all change observed firing.
Absolute current includes the experimental holding term.
Never report the marker as biological rheobase.

## Frozen independent manufactured tests (not run)

Proposed source is
`data/empirical/human_patchseq/ordinary_equilibrium_marker_candidate.py`.
Prospective test
`tests/test_ordinary_equilibrium_marker_candidate.py` imports it via
canonical root package path, with standard library only. Tests use
Decimal precision 80 and an independent direct stationary
I(V) and component-by-component Jacobian trace/determinant
calculation at the returned voltage. They fix ABS+REL*|reference|
= 2e-12+3e-12*|reference| in each scalar's own units, not a physical
spike/voltage gate. These are artificial equation identities and
deliberate abstention checks.

The first unittest method fixes four classes of manufactured input:
determinant-first; trace-first; exact double-zero; and zero adaptation.
It requires stationary numerical values and stable signs 0.01 mV
below the marker; instability sign at 0.01 mV above as prescribed.
It also checks fixed ±1 mV threshold offsets in the first two
classes, inverse marker targets 55 and 90 pA respectively,
independent direct equation and Jacobian consistency, the achieved
rounded inverse difference, and no reinterpretation of the
threshold marker. The second unittest method retains all previous upper-clip
and cutoff abstentions, inverse beyond cutoff, invalid and
nonfinite parameters, booleans, extreme unrepresentable ratio, and
unconditional actual release refusal. The prospective revision adds
the two returned-voltage counterexample refusal assertions above,
without changing any previous assertion, fixture, tolerance, or
method. Neither the original nor revised source has run; the
earlier source/test/document bytes remain frozen as a separate
historical pre-review proposal, not as a passing test.

The test file has exactly two unittest methods (not a claim of two
passed tests). No package is installed, no run performed; this
frozen candidate remains unverified pending independent review
and standard test collection of exactly two new methods, with no
skip. Proposed command from project root only after authorization:

    PYTHONPATH=. python -B -m unittest discover -s tests -p 'test_ordinary_equilibrium_marker_candidate.py' -v

No global import/workflow changes; no acquisition or data interfaces.
The earlier failed conditional stream and observed-path projection
receipts, native/independent full-horizon comparison requirements,
source-role integrity requirements, and held-out gates are immutable.
Actual recovery remains blocked by official workspace/source
verification and independent numerical admission. This mathematical
proposal has no clinical application or biological claim.
