# Synthetic-only peak-normalized conductance fixture

This opt-in CPU numerical fixture is separate from production or biological
simulation. There is no integration, dispatch change, parameter fitting,
raw-data access, default change, or claim about an actual neuron or synapse.

## Predeclared numerical contract

For arbitrarily chosen synthetic time constants 0 < tau_r < tau_d, with
tau_d/tau_r >= 1.01, a single event of magnitude w nS has response

    h(t) = w K [exp(-t/tau_d) - exp(-t/tau_r)], t > 0

and zero for time at or before its declared arrival. The time of the
continuous peak is

    t_p = tau_r tau_d log(tau_d/tau_r) / (tau_d - tau_r)
    K = 1 / [exp(-t_p/tau_d) - exp(-t_p/tau_r)]

Thus w is an isolated continuous peak marker, **not** the conductance
increment on arrival. The grid-sampled peak can be lower; overlapping events
may sum above an individual event's peak. The candidate uses two nonnegative
states per channel: a decaying fast trace r and the conductance g.
For a_r = exp(-dt/tau_r) and a_d = exp(-dt/tau_d), before the next
arrival,

    g' = a_d g + (a_d - a_r) r
    r' = a_r r

At the arrival, add K w to r, leaving g unchanged.
The difference is evaluated as
a_d [-expm1(-dt(1/tau_r - 1/tau_d))], avoiding subtraction
of nearly equal exponentials. The present fixture rejects invalid or
unrepresentable arithmetic rather than clipping it. First call is tick zero;
time advances by exactly the declared grid step thereafter. Positive delays
must be exact decimal integer multiples of the step in the separate fixture
arrival helper. No changes to the project's live delay contract.

The reported model current g(E_rev - V) is a sampled mathematical value,
not a voltage-clamp measurement. Units are nS, mV, pA, ms. Only explicit
arbitrary fixture potentials and conductances are used; independent channels
are not asserted to represent biological excitatory or inhibitory classes.
The fixture does not integrate voltage or simulate learning.

## Frozen evaluation arms and acceptance

- Synthetic time constants (0.5,4), (1,10), (2,20) ms; independent
  second channel (1,10) ms; timesteps 0.2, 0.1, 0.05 ms.
- Float64: rtol=1e-10, atol=1e-12; float32: rtol=1e-5,
  atol=1e-6. Compare every fixed-grid sample with an independent direct
  convolution of all delivered events using the continuous response formula.
- Each 80 ms arm uses at most 1601 ticks, within the 3000-tick bound.
  Test isolated impulses, overlapping and coincident events, independent
  channels, causality/quiet state, analytic continuous peak, discrete peak,
  decay, finite-grid area, reversal zero and sign crossing, exact-grid delay refusal,
  nonfinite/invalid input and deterministic checkpoint/resume.
- Run the seven test methods with one CPU thread, wall limit 30 s, virtual
  memory ceiling 512 MiB (stricter than RSS bound), no GPU or new dependencies.
  No live runtime import, network, source data, empirical tuning or broader
  workload. Fail if any arm fails; do not relax tolerances or retry by
  reducing scope. The prior immediate-jump baseline is mathematically
  distinguished at arrival; live Torch default parity is not executed by
  this isolated NumPy fixture. The packet contains no edits to Core.
- CPU environment: the project already declares NumPy in its requirements.
  This fixture requires no additional dependency, platform or backend.

## Interpretation limit

Positive response onset-to-peak times in electrophysiology do not directly
identify this kernel's rise time constant; recording filters, clamp mode,
effective holding potential, access resistance, dendritic effects and
reversal potential must be independently established. Reported current
polarity depends on the instrument convention and need not equal this
model's current convention. A recorded pre-spike-to-response latency is not
an isolated axonal delay. No empirical value is estimated or assigned by
this synthetic fixture. Actual model evaluation requires separately
authorized, identified paired recordings and independent held-out trials.
