# Event-driven conductance LIF runtime

## Scope

`EventDrivenConductanceLIF` connects sparse conductance events to a
single-compartment LIF population. It maintains an active set containing
neurons with residual excitatory/inhibitory conductance or a non-zero
refractory timer. Only those neurons and newly event-targeted neurons are
integrated on each logical step.

The runtime uses the conductance equation

`I_syn = g_e (E_e - V) + g_i (E_i - V)`

with conductances decaying exponentially between events. Units are nS, mV,
and pA, so nS·mV = pA. The current is evaluated from the post-decay,
post-arrival conductance at the start of the discrete LIF integration step,
matching the existing `ConductanceSynapses.step` reference convention.

## Active-set and lazy-state rules

- Event targets are merged with the previous active set.
- Active neurons are integrated every logical step; time steps must therefore
  be consecutive while this runtime is used.
- A neuron is removed from the active set only when both conductances are at
  or below their configured cutoffs and its refractory timer has expired.
- Inactive neurons have zero stored conductance and are advanced analytically
  under zero synaptic current when a later event reactivates them.
- State uses dense backing tensors but event-step numeric validation, gathers,
  and writes are limited to selected active/event neurons. State is mutable and
  must not be shared concurrently without synchronization.
- Dense state snapshots are explicit O(batch × neurons) operations and are
  not part of the sparse step path.

## Residual-conductance truncation

Exponential conductance decay approaches zero asymptotically, so a non-zero
cutoff is required to retire an otherwise permanently active neuron. When a
channel is truncated at conductance (g_c), the runtime accumulates the
conditional passive-membrane voltage error budget

`epsilon_V <= g_c * tau_syn * D_max / C`

where (D_{max}) is the configured assumed maximum absolute driving force,
`tau_syn` is that channel's decay constant, and `C` is membrane capacitance.
The excitatory and inhibitory contributions are added per neuron.

This is an engineering error budget, not an unconditional bound on spike
identity or spike-time error. It is valid only while the configured driving
force bound is respected; a small voltage perturbation can still change a
threshold decision for a neuron already close to threshold. Cutoff sensitivity
must be tested against a dense no-truncation reference over relevant operating
ranges.

## Integration and validation

The runtime accepts `SparseConductanceEvents` produced by
`ActiveEventProjector`, or a sequence of event batches delivered by
`SparseEventQueue`. It coalesces duplicate targets and separates excitatory
and inhibitory increments before updating conductance state.

Tests cover dense-reference equivalence with truncation disabled, E/I current
signs and decay, residual-conductance active-set retention, cutoff error
accounting, lazy reactivation, delayed queue delivery, and invalid-state
handling.

## Limitations

- Current-based lazy LIF and conductance-driven LIF are separate runtimes.
- This is a discrete-time active-set integrator, not an exact continuous-time
  event solver. Active neurons still receive one integration update per
  logical step.
- No receptor subtypes, NMDA voltage block, stochastic release, short-term
  plasticity, continuous delays, AdEx adaptation, dendritic compartments, or
  conductance-aware STDP are included.
- No CUDA/MPS speedup is claimed. Dynamic active-set operations, variable
  tensor lengths and accelerator synchronization may dominate execution.
- The current implementation is a correctness-first Torch reference path;
  hardware-specific sparse kernels are a later optimization milestone.
