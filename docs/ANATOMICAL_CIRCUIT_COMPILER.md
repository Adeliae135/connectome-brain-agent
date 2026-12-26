# M2: deterministic anatomical circuit compiler

`core/anatomy/biological_circuit_compiler.py` compiles an explicit
`BiologicalCircuitSpec` into the existing `SparseConnectivity` runtime
representation.

The compiler requires caller-supplied population sizes, connection
probabilities, conductance weights, delays, and known presynaptic polarity.
It never fills missing biological values. Ordered neuron pairs are sampled
independently with a seeded CPU generator; autapses are excluded for
within-population projections. A candidate-pair cap prevents accidental
quadratic memory explosions.

Each generated edge retains its source connection ID and evidence records.
Per-edge delays are returned as metadata because the current sparse runtime
does not yet implement delayed event queues.

## Scientific limits

This is a stochastic engineering realization of population-level parameters,
not a reconstruction of measured individual synapses. It does not model
degree distributions, spatial geometry, cell morphology, laminar-specific
probability tables, receptor kinetics, or structural plasticity. Those must
be supplied by evidence-backed specifications and later compiler stages.
Generated edges must not be relabelled as measured connections.
