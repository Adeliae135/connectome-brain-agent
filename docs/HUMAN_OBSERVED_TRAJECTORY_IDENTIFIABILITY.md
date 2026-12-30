# Observed-trajectory identifiability diagnostic

## Scope

This is an additive, evaluation-only diagnostic of a **specified
phenomenological model**, not a voltage solver, human-data reader,
fit, optimizer, model promotion, or inference of a biological
mechanism. It follows the existing current-driven AdEx units,
clipped exponential, cutoff/reset and adaptation conventions in
the human Patch-seq modules, but does not import an acquisition,
simulation or optimization module. Known passive coefficients,
threshold-plus-known-offset, slope/cutoff/reset/baseline and
initial V,h,w are explicit. The observed piecewise-linear voltage
path, held absolute current and explicit reset events are
conditioned on: no synthetic forward voltage trajectory is solved.
Current version accepts bounded complete observations (16,384
segments,256 windows), not a full raw human experiment.

The preceding synthetic tests showed predictive improvement but
failed mechanism specificity or latent-state intervention support.
Those are distinct terminal results, not claims that dynamic
history is biologically identified or fundamentally inseparable.
An observed voltage/current/spike residual offers a more direct
identifiability diagnostic than a dot product between two latent
states or a count/first-event endpoint score.

## Input and residual

KnownCell fixes C[pF], g[nS], EL[mV], effective fixed VT[mV]
(including a known offset; VT and offset are not separately
identified), Delta[mV], cutoff/reset/baseline and initial V0,h0,w0.
Parameters are kappa (dimensionless, 0..0.2), tau_h[ms], a[nS],
tau_w[ms], b[pA]. Each Segment supplies finite contiguous times,
V_start, V_end_pre and held **absolute** I[pA]. Event discontinuities
must be explicit at the right edge, V_end_pre exactly the declared
cutoff and reset_post exactly the known reset, then next V_start
must equal that post-event observation. No event inference, hidden
resampling, interpolation across a reset or refractory model.
Malformed/ambiguous timing or reset convention is rejected; this
strict artificial reset contract is not a claim that biological
recordings naturally conform. A future source-specific adapter
would need separately justified measurement/observation semantics.
A complete contiguous segment-index window partition covers every
supplied segment, including unscored-purpose intervals; gaps cannot
be silently omitted. V is linearly interpolated **within** each
supplied segment, a declared observation approximation, and I is
piecewise held. Reset time is observed and held fixed in parameter
derivatives.

For continuous portions of the given observation:

    h' = ((V - Vbaseline) - h)/tau_h
    w' = (a*(V - EL) - w)/tau_w
    E  = g*Delta*exp(clamp((V - VT - kappa*h)/Delta,-50,20))
    C*V' = -g*(V-EL) + E - w + I

At a declared event h is unchanged, w += b, and the given
voltage reset is a discontinuity. For a window the residual is

    R = C*sum(V_end_pre - V_start)
        + integral[g*(V-EL) - I] dt - integral[E - w] dt.

The sum explicitly excludes observed reset jumps from the
continuous capacitive contribution. R is pA*ms. The Jacobian
columns in fixed order (kappa,tau_h,a,tau_w,b) have units
pA*ms/kappa, pA*ms/ms, pA*ms/nS, pA*ms/ms, pA*ms/pA.

## Analytic conditional propagation and sensitivities

For a local observed linear input x(t)=x0+m*t, filter q'= (x-q)/tau,
let u=t/tau, e=exp(-u), F0=1-e, F1=t-tau*F0. Then

    q(t) = q0*e + x0*F0 + m*F1
    dq/dtau = q0_tau*e + (q0-x0)*e*u/tau
              + m*(-F0 + u*e)

For w multiply the input convolution by a; propagate a, tau_w
and b sensitivities, adding one to the b sensitivity at each
event. h and its tau sensitivity remain continuous. Known
initial states have zero parameter derivatives. Use expm1 and
small-u series for F1 and its derivative.

In the interior clipping region, z=(V-VT-kappa*h)/Delta, the
integral residual sensitivity integrand is

    [g*exp(z)*h, g*exp(z)*kappa*h_tau, w_a, w_tau, w_b].

On strict clipping plateaus the first two exponential-drive
columns are zero; the w columns persist. Since observed V is
linear and h is analytic, z' is a constant plus a single
exponential, at most one interior extremum. Divide into monotone
pieces at that analytic extremum, locate each clipping crossing
with bounded bisection (80 iterations, bracket width
1e-12*max(1,segment_duration) ms). E is continuous at isolated
crossings, so no moving-boundary derivative term is introduced.
A constant/near-constant kink plateau or unresolved classification
is a differentiability abstention, never a silently omitted
segment. Interior and strict clipped pieces are integrated by
fixed 8/16 Gauss-Legendre rules; per-component sum of absolute
coarse/fine differences is compared to component atol plus rtol
times absolute window integral/Jacobian component. Default
component atols 1e-8 in the above six component units (residual
integral and five sensitivities), rtol1e-8. A miss abstains; these
differences are numerical convergence estimators, NOT rigorous
error bounds. The linear observed leak and held current integral
are exact under the declared interpolation. No additional
scientific gate is changed.

## Explicit uncertainty and local rank

For a complete residual Jacobian J, supply explicit positive
parameter scales in the five parameter units, and full symmetric
positive-definite covariance Sigma of *integrated residual
measurements* in (pA*ms)^2. No silent independence assumption,
including adjacent windows sharing observed voltage endpoints.
Whiten by a Cholesky factor L L^T=Sigma:

    J_scaled = L^{-1} J diag(parameter_scales).

Report dimensionless singular values, numerical rank with standard
machine-epsilon matrix-size tolerance, and condition number only
if full numerical rank. Missing singular dimensions when fewer
than five windows are zero. A caller-declared threshold (default 1)
on the smallest singular value reports whether the local linear
model resolves all scaled parameter directions at that declared
noise scale. It is an engineering diagnostic, not a confidence
interval, global uniqueness, empirical validity or biological
proof. Covariance, scales, quadrature thresholds and noise threshold
must be declared independently of desired outcomes.

Degeneracies are informative: kappa=0 makes tau_h locally
unidentifiable, no spikes removes b sensitivity, and clipping can
remove sensitivity to history. In a narrow-voltage small-signal
spike-free case with Vbaseline=EL and equal time constants,
the history and ordinary adaptation first-order filters coincide,
and only a weighted sum of their gains is seen. In the ideal
unclipped exact nonlinear model with fixed-voltage observation and
nonzero step x, the exponential history term can produce higher
harmonics while ordinary adaptation contributes a single
exponential; distinct poles/harmonic amplitudes can theoretically
distinguish them in noiseless continuous observations. Those weak
higher harmonics may be practically unobservable. Observed V/I
residual sensitivities are not the latent H/W state-dot test,
and this diagnostic neither resolves the prior failure nor
selects a mechanism. If observability cannot be established,
retain a simpler phenomenological ordinary-adaptation baseline
without claiming separate history dynamics.

## Manufactured tests only

Tests use independently derived constant-voltage and linear-filter
closed forms, known reset-jump algebra, central finite differences
on the same fixed observed path (all five parameters, including a
mixed clipping crossing), strict clipped/kink cases, equal-time-
constant/no-spike/kappa-zero singularity, explicit covariance and
parameter scaling, rank deficiency and malformed/abstention guards.
Finite-difference step 1e-5*max(1,abs(parameter)), comparison
abs tolerance1e-6 and rel2e-5. Closed-form checks use explicit
analytic tolerances (generally atol1e-8,rtol2e-10). The exaggerated
small conductance in one fabricated mixed-clip fixture keeps a
large clipped exponential numerically moderate for central
difference subtraction; not a cell estimate. No V simulator,
optimizer, human source or old experimental traces run in tests.
