# Opt-in sampled OU current AdEx reference (V2)

## Scope

Stochastic neuron dynamics is a distinct research direction from deterministic
AdEx/LIF kernel parity. This component provides one reproducible, engineering
reference for a minimal colored-current mechanism. It is not a calibrated
human neuron, an empirical parameter source, a continuous-time stochastic
solver, or a promoted runtime implementation. Existing deterministic AdEx/LIF
models, spike definitions, fitting gates and hardware qualification remain
unchanged and are retained as baseline comparators.

The prior repeated-noise training-only result demonstrated an incompatibility
between a shared-state deterministic prediction and the observed repeat-count
constraints for one cell, not proof of an intrinsic biological noise source.
See [the negative analysis](HUMAN_NOISE_TRAINING_NEGATIVE_ANALYSIS.md).
The earlier synthetic stochastic numerical screens also abstained under the
strict paired-path event gate (0/8, 2/8 and 5/8 in distinct experiments).
The previous [native-grid](NATIVE_STOCHASTIC_SYNTHETIC_NUMERICS.md) and
[finer-streamed](FINER_STREAMED_STOCHASTIC_SYNTHETIC_NUMERICS.md) results
are preserved and are not evidence for this new mechanism.

## Model and grid contract

Let `eta[k]` be an additive current in pA at the left boundary of outer
AdEx tick `k`, with explicit stationary standard deviation `sigma` in pA
and explicit correlation time `tau > 0` in ms. A zero-mean
Ornstein-Uhlenbeck (OU) current has the sample transition

```text
a = exp(-dt / tau)
b = sigma * sqrt(-expm1(-2 * dt / tau))
eta[k+1] = a * eta[k] + b * epsilon[k]
epsilon[k] ~ standard normal, independent per batch/neuron lane and tick
```

In exact arithmetic these are the OU endpoint transition coefficients,
and with zero initial noise the marginal variance at time t is
`sigma^2 * (1 - exp(-2*t/tau))`. The implementation rounds the
coefficients to the chosen CPU float32 or float64 dtype and rejects
unrepresentable positive-noise coefficients. Both parameters are explicit;
there is no default noise amplitude or time constant. A subsequent
scientific protocol should freeze tau prospectively and consider only the
smallest additional amplitude degree of freedom unless independent TRAIN
evidence supports identifying more parameters. Values in the unit tests are
manufactured engineering fixtures, not estimates of biological noise.

The initial noise is exactly zero, not a sample from the stationary
distribution. The first interval therefore uses zero OU current even in
the positive-noise arm. At genuine logical tick zero, the original drive
is passed unchanged to the deterministic step, without an addition.
At later positive-noise ticks, exactly zero noise lanes select the
original drive rather than the sum, preserving signed-zero drive bits.
For each outer tick:

1. Add the *left-boundary* `eta[k]` to the supplied drive current and hold
   that added current constant over all deterministic Euler substeps.
2. Call the unchanged heterogeneous AdEx step including its existing
   exponential clamp, voltage/reset/adaptation update and at most one
   emitted spike per outer tick.
3. Draw the single shaped innovation and form the next OU state
   `eta[k+1]` for the following interval. The noise is not reset by a
   spike or voltage reset.

Once the positive-noise tick completes, its next-boundary noise sample is
stored even at the end of a chunk. The trace's `applied_noise_pA[k]`
is the left sample actually used for that tick; voltage, adaptation and
spikes are the resulting end-of-tick states/events. The final runtime
state contains the next left sample.

This is a causal, discrete sample-and-hold coupling of an exact sampled OU
transition to the existing numerical AdEx baseline. An exact OU endpoint
transition does not integrate the continuous OU path inside the interval,
resolve continuous threshold crossing, prove convergence of the coupled
neuron or qualify any continuous SDE. Changing dt changes the model/grid
contract and the shaped sequence of draws; a reused seed across different
grids does not establish paired-path coupling. Numerical convergence of a
new method requires a separate prospective protocol and common-path
construction, not a change to the previous gates.

The mechanism is independent current fluctuation only. It is not an
escape-hazard model, stochastic synaptic release, receptor-channel noise,
shared population noise, a hidden-state estimator, or a claim about which
source causes measured repeat variability.

## Explicit seeds, checkpoint and ownership

Use the owning functional package
`core.dynamics.stochastic_ou_adex`. The caller supplies the ordered
heterogeneous neuron configuration, dt, substep count, tau, sigma, seed
(integer 0 through 2**63-1), batch size and dtype. There is no implicit
initialization seed and no implicit noise parameter.

The reference owns no live model or hidden RNG across calls. Each chunk
clones the validated caller-owned CPU generator state and neuronal/noise
state, and uses a local CPU generator. Every positive-noise outer tick
makes exactly one fixed-shape [batch, ordered neuron] normal draw with
the declared dtype. The explicit `rng_draw_steps` counter counts these
shaped draws, not individual primitive random words. It must equal
logical_step in the positive-noise arm and zero in the zero-noise arm.
A mismatch is rejected. The zero-noise arm calls the unchanged
deterministic step with the original drive, retains zero OU state, and
never advances the generator. It bypasses even addition of a zero
current to the input. Normal draws do not use global RNG state.

A separate `stochastic_ou_adex_runtime` checkpoint section contains:

- voltage and adaptation state tensors, plus current noise state;
- CPU uint8 generator-state tensor including its opaque internal stream
  position and explicit seed/draw-step provenance;
- logical step, ordered identities, immutable genesis batch size/dtype,
  configuration fingerprint and trajectory fingerprint binding those
  genesis fields, seed and RNG context;
- RNG algorithm identifier, Torch version/build, OS, machine, byte order,
  current Torch thread-count context and CPU dispatch capability if
  reported by the Torch build.

Restore validates the exact configuration, immutable genesis geometry
and trajectory fingerprint, state metadata, counter, seed compatibility
and RNG state representation. Replacing progressed tensors with a new
batch shape or dtype cannot silently preserve the old RNG stream. Schema
version 2 rejects the unpublished earlier schema rather than migrating
an ambiguous stochastic trajectory. It does not reseed a
continued trajectory or silently change devices/dtypes. At genesis and
in the zero-noise arm the generator must be unconsumed and noise zero.
The API can check the enclosing snapshot logical step. All returned
state and exported/restored section tensors are owned copies. The caller
must preserve input cursor, fixed ordered batch lanes and subsequent
input segments, and must not mutate supplied inputs concurrently.

The checkpoint section is suitable for the existing generic
BrainStateSnapshot/BrainStateManager container. It is a compatibility
contract, not an authentication mechanism for arbitrary hostile checkpoint
bytes: a trusted checkpoint transport and its integrity checks remain
necessary. In particular, an opaque RNG state and a logical counter are
not an independently authenticated proof of how many draws were made.
Same-grid, same-shape, same-dtype continuation on the same host and CPU
execution context is the intended engineering reproducibility scope.
A matching reported context is not independently authenticated hardware
identity: CPU capability may be unreported, and matching fields do not
prove identical execution on a different host. Cross-host, cross-platform,
cross-Torch-build, GPU/MPS or changed batch-shape bit reproducibility is
not claimed.

Both float32 and float64 are supported on CPU without new dependencies.
The caller cap `max_trace_elements` bounds the four returned trace
tensor element counts. It is not a wall-time, allocator, process-tree or
RSS guarantee: intermediate tensor/list storage, input size, neuron
vectors and runtime overhead still need an independent resource budget.
This full-trace reference is not a large-scale sparse kernel.

## Prospective source-only regression

The additive test file contains 14 test functions / 31 parameterized
fabricated CPU test cases. It checks:

- deterministic zero-noise equality in float32/float64 and 1/4 substeps,
  using integer-view bit comparisons, unchanged generator state and no
  global RNG changes;
- exact shaped-draw recurrence, first native-grid left-sample causality,
  first-tick and later zero-lane signed-zero drive preservation with a
  deterministic-step spy, same-seed recurrence and different-seed variability;
- a fixed 4,096-lane transient OU moment/lag smoke fixture, including
  voltage variability for an identical supplied drive;
- same-dtype disk checkpoint round trip and bitwise chunk continuation for
  both CPU dtypes, no input/return/section tensor aliasing;
- incompatible configuration, progressed batch/dtype changes, trajectory
  fingerprint, typed fields, counter/seed/context,
  nonfinite/unsupported input, invalid/under-resolved coefficients and
  trace-cap rejection.

The finite-ensemble bands check only the manufactured OU law; they
neither infer noise parameters nor supply observed firing statistics.
These tests are proposed source, not actual executed evidence at the
time of drafting. A future independent source review and ordinary CPU
CI are required. No raw/held recording has been read, fitted, simulated
or scored here.

## Unchanged public source context

The source audit used main commit
`0d9920befd7ec590710e6d5fb6a8d8ea51c05e37`, tree
`04cbac0681e0bb04c6c2e6e39c26b9d5b8a779e6`.

| Existing public context | Git blob |
|---|---|
| core/dynamics/adaptive_dynamics.py | fc5ca48c763301601bfe5e7469962593b2a97818 |
| core/dynamics/heterogeneous_adex.py | f67ea2967343bb4ed25e7dec27a5fe2e2207b151 |
| core/dynamics/adex_runtime_state.py | 6cadf07538b9a8149aa15c0bf2f149f207b86b91 |
| core/dynamics/heterogeneous_adex_runtime_state.py | 52bd1333c10cc1ef9a26618acc44e408441bcfa6 |
| core/state/brain_state.py | daad017e904e8d639baf3877da8beafcd471f0e2 |
| core/_legacy/adaptive_dynamics.py | 928352bde523e8f6fc2327cfcc423e76763546f0 |
| core/_legacy/heterogeneous_adex.py | 71fe334b904e7678f63a6080ca8026fb78310630 |
| core/dynamics/receptor_synaptic_dynamics.py | 074ac8addaad9c681a1e2e612be6a189b5097e27 |
| docs/HUMAN_NOISE_TRAINING_NEGATIVE_ANALYSIS.md | b80e50f25974cfb0fe5e7fec991f62b65b27083a |
| docs/NATIVE_STOCHASTIC_SYNTHETIC_NUMERICS.md | aaa87c64026682063db340494ed273d48c846c72 |
| docs/FINER_STREAMED_STOCHASTIC_SYNTHETIC_NUMERICS.md | 3e28d386cddf28331102a5aa48f092b2d33828fd |

No source file in this table is modified by the additive component.
There is no default runtime, biological model, calibrated parameter,
synaptic learning policy or CUDA/MPS kernel change. Future biological
evaluation must be separate, predeclared, provenance-bound and must
preserve deterministic baseline comparisons and all prior failed gates.
