# Micro Multi-Compartment Tier Executor

`core/multiscale/micro_multicompartment_executor.py` adapts the existing
`MultiCompartmentDendriticNeuron` to the adaptive multi-scale runtime's
MICRO tier.

## Executed model

The executor delegates to the existing reduced morphology-aware model:

- a connected tree of passive dendritic cable compartments;
- axial coupling between neighboring compartments;
- an active AdEx soma;
- soma adaptation state;
- explicit-Euler dendritic integration and configured AdEx substeps.

This is a useful engineering bridge between the existing Meso LIF population
and morphology-aware single-neuron models. It is **not** a full biological
reconstruction, a multi-channel Hodgkin-Huxley model, or an empirically fitted
cell unless the morphology and parameters are supplied and validated from
appropriate experimental data.

## Runtime contract

`MicroSimulationRequest` carries a current trace with shape
`[time, batch, compartments]`, a `NeuronMorphology`, timestep, soma
parameters, and soma substeps.

`MicroRuntimeState` preserves the final compartment voltages and soma
adaptation, together with logical simulation time and a deterministic
configuration fingerprint. The fingerprint covers morphology, compartment
and axial parameters, AdEx parameters, timestep, and soma substeps.

The executor rejects:
- a non-MICRO tier or an incorrect payload type;
- a nonzero logical step without a complete runtime state;
- state logical-step or configuration-fingerprint mismatches;
- current traces whose compartment dimension differs from the morphology.

The existing model enforces its conservative dendritic timestep limit and
validates state/current shape, device, dtype, and finite values.

## Validation

Tests cover direct execution, runtime orchestration, resume continuity,
configuration mismatch rejection, and split-run equivalence against a single
uninterrupted simulation.

No automatic Meso-to-Micro conversion is provided. A population-rate or
homogeneous LIF state cannot reconstruct dendritic voltages, soma adaptation,
cell morphology, or compartment-specific dynamics. Such a transition needs
an explicit, separately validated state-initialization or assimilation method.

## Known model limitations

- Dendrites are passive compartments; active dendritic ion channels are absent.
- The soma is AdEx, not a full conductance-based channel model.
- Axial currents use the previous voltage state, so the operator-split update
  should be checked under timestep refinement for each intended morphology.
- The scheduler's tier cost values remain abstract estimates, not measured
  hardware costs.
