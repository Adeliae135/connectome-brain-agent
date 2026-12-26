# Meso Recurrent LIF Tier Executor

`core/multiscale/meso_recurrent_executor.py` adapts the existing `TorchRecurrentPopulationBackend` to the adaptive multi-scale runtime's MESO tier.

## What executes

The adapter delegates to the established recurrent population implementation:

- homogeneous LIF neuron population;
- sparse directed connectivity;
- excitatory and inhibitory conductance-based synapses;
- one-step delayed synaptic event propagation;
- pair-based STDP;
- complete resumable population state, including pending events and plasticity traces.

The adapter does not duplicate neuron or synapse equations. It wraps the existing reference backend and returns voltage, spikes, synaptic currents, weights, metadata, and final state through `TierExecutionResult`.

## State continuity

The executor accepts state from the orchestration context or from the request, but rejects supplying both. It checks the logical step and configuration fingerprint before resuming. A nonzero logical step without a complete runtime state is rejected. The underlying population backend validates the state fingerprint against topology and dynamics parameters.

The tests cover direct execution, wrong-tier rejection, resume continuity, adaptive-runtime integration, and equivalence between uninterrupted and split/resumed simulations.

## Scientific and engineering limits

This is a homogeneous LIF population at the Meso tier, not a detailed cortical microcircuit reconstruction. It does not add laminar identity, cell-type diversity, morphology, or empirically fitted connectivity. Pair-STDP remains the existing local learning rule; this adapter does not infer reward signals.

No Macro-to-Meso or Micro-to-Meso state conversion is included. A rate variable in the Macro model is not sufficient to reconstruct individual membrane voltages, refractory states, synaptic conductances, STDP traces, and pending events. A conversion must be designed and validated separately rather than invented by the executor.
