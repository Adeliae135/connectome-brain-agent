# M4: morphology-aware dendritic neuron baseline

`core/dynamics/multicompartment.py` adds a validated compartment-tree representation
and a reduced multi-compartment neuron:

- one active AdEx soma;
- passive dendritic cable compartments;
- axial conductance coupling between connected compartments;
- injected current at any compartment;
- explicit compartment voltages and soma adaptation state;
- time/batch/compartment simulation traces.

## Numerical method

Axial currents are computed from the previous voltage state. Dendritic
compartments use explicit Euler integration; the soma delegates to the
existing AdEx integrator with configurable substeps. A conservative
time-step limit is derived from each passive dendritic compartment's
capacitance, leak, and incident axial conductance. Smaller-step convergence
tests are required before using this model for scientific inference.

## Scientific limits

This is not a morphology reconstructed from microscopy or a fitted cell
model. Dendrites are passive; there are no active dendritic ion channels,
branch-specific nonlinearities, spine compartments, calcium dynamics,
NMDA nonlinearities, axonal compartments, stochastic synaptic release,
or measured cell-specific parameters. The test morphology and values are
synthetic fixtures, not empirical biological data.
