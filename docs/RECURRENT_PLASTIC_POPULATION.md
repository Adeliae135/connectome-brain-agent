# Recurrent plastic population runtime

This reference runtime closes the first recurrent learning loop for a homogeneous
LIF population:

1. Conductance state decays and pending excitatory/inhibitory events are applied.
2. Each neuron integrates external plus synaptic current and emits spikes.
3. Spikes are projected over a directed sparse edge list.
4. Projected events are queued for the next integration step.
5. Pair-based STDP updates edge weights for subsequent transmissions.

## Tensor contract

- External current: [time, batch, neuron].
- Spike snapshot: [batch, neuron].
- Edge endpoints: [edge], directed presynaptic to postsynaptic indices.
- Plastic weights: [batch, edge], measured here as conductance increments in nS.
- Conductance state is flattened internally as [batch * neuron].

Each batch lane is an independent simulation. Connectivity topology is shared,
while STDP traces and weights are batch-specific.

## Timing and update order

A spike at step t produces a conductance event consumed at step t+1. The
transmission uses the weight present when the spike is emitted. STDP then
updates weights, which affect later emitted spikes. This ordering prevents
within-step algebraic loops and makes event timing reproducible.

## Scope and limitations

The initial implementation supports homogeneous LIF neurons and pair-based
additive STDP. It is a software integration baseline, not a biologically fitted
circuit. It does not yet include AdEx populations, heterogeneous cell classes,
axonal delay distributions, receptor subtypes, stochastic release, short-term
plasticity, dendrites, structural plasticity, neuromodulation, or morphology.
The model currently uses one shared excitatory and one shared inhibitory
conductance state per postsynaptic neuron. More detailed receptor populations
will require an expanded conductance-state contract.

Before optimizing or selecting a production backend, validate timestep
convergence, event-order semantics, firing-rate stability, E/I balance,
plasticity outcomes, and equivalence across CPU/CUDA/MPS.
