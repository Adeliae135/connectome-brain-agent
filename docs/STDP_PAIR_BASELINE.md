# Pair-based STDP reference implementation

The first plasticity rule is additive, pair-based spike-timing-dependent
plasticity (STDP), kept separate from neuron integration and conductance events.

## Rule

For each directed synapse i -> j:
- The presynaptic trace decays with tau_plus and increments on a presynaptic spike.
- The postsynaptic trace decays with tau_minus and increments on a postsynaptic spike.
- A postsynaptic event potentiates by A_plus times the prior presynaptic trace.
- A presynaptic event depresses by A_minus times the prior postsynaptic trace.

Old traces are decayed, updates are computed from those prior-event traces, and
current-timestep spikes are then recorded. Exact simultaneous pre/post events
therefore contribute no pair update. Weights are clipped to configured bounds.

## Tensor contract

- Spike inputs: [time, batch, neuron] for simulate; [batch, neuron] for step.
- Edge endpoints: int64 vectors [edge], defining fixed directed connections.
- Traces: [batch, n_pre] and [batch, n_post].
- Weights and weight changes: [batch, edge].

Batch lanes have independent traces and weights. This prevents state leakage
between independent samples.

## Limitations

This is an engineering baseline, not a fitted biological model. Triplet rules,
voltage dependence, dendritic effects, eligibility traces, neuromodulation,
structural plasticity, and learned delays are out of scope. Parameters are not
claimed to fit a specific organism, brain region, or recording dataset.

The rule is not yet coupled automatically to NeuralRuntime or ConductanceSynapses.
A later integration must specify how weights scale event amplitudes and how
updates synchronize with backend spike events. Cross-backend equivalence needs
timestep convergence and spike-timing validation.
