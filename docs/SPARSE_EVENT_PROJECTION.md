# Sparse spike-event projection

This stage introduces a sparse directed edge-list projector between neuron
populations. It is separate from neuron integration, conductance decay, and
synaptic plasticity.

## Contract

- Presynaptic spikes: boolean tensor [batch, n_pre].
- Directed edges: int64 pre/post index vectors [edge].
- Edge strength: non-negative conductance increment in nS.
- Edge type: boolean excitatory/inhibitory selector [edge].
- Optional plastic weights: [edge] or [batch, edge].
- Output: excitatory and inhibitory conductance increments [batch, n_post].

Multiple active edges targeting one postsynaptic neuron are summed. Duplicate
edges are valid and accumulate. Graph topology and baseline edge weights are
immutable in this component; plasticity state can be passed separately on each
projection call.

## Timing semantics

The projector produces events from one spike snapshot. A population simulation
must enqueue the result and apply it on the next integration step. This makes a
minimum one-step propagation delay explicit and avoids order-dependent updates
inside a single time step.

## Limitations

This is a reference projection component, not yet a full recurrent population
simulator. It does not model axonal delay distributions, receptor subtypes,
stochastic release, short-term plasticity, or structural plasticity. GPU
scatter accumulation may not be bitwise deterministic on every backend. Backend
equivalence and timestep-convergence tests are required before performance
selection.
