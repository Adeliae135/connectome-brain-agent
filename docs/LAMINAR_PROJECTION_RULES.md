# M3: evidence-traceable laminar projection rules

`core/anatomy/laminar_connectivity.py` introduces a data-driven rule layer above
`BiologicalCircuitSpec`. A rule specifies source and target cortical layers,
optional cortical-area and cell-class filters, a population-level connection
probability, conductance weight, delay, and evidence records.

`expand_laminar_projection_rules` deterministically expands a rule over
matching populations into explicit `CircuitConnection` records. It does not
mutate the source specification. Rule identifiers and evidence are retained,
and dataset identifiers are added to the circuit manifest.

## Evidence and scientific boundaries

The module contains no hard-coded biological projection probabilities or
weights. Every numeric value must be provided by the caller and its evidence
class must remain visible. Tests use synthetic values labelled as model
assumptions; they are fixtures, not claims about mouse or human cortex.

A layer-to-layer rule is still a population-level abstraction. It does not
specify individual axonal arbors, dendritic targeting, synapse counts per
neuron, spatial geometry, or cell-type-specific measured distributions.
