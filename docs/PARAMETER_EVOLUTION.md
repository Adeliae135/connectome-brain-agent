# Bounded Neural Parameter Evolution

This module is the first parameter-search primitive for the evolutionary efficiency track. It creates immutable, seeded parameter proposals. It does not modify a running neural model, train a candidate, change connectivity, or select an evolutionary winner.

## What is implemented

- Explicit scalar parameter schemas with units, hard lower/upper bounds, mutation scale, evidence class, and provenance string.
- Immutable parameter genomes with generation and parent lineage.
- Seeded Gaussian mutation with per-parameter mutation probability.
- Boundary reflection rather than silent clipping.
- Exact schema and range validation.
- Optional caller-supplied cross-parameter invariant validation.
- An initial AdEx/conductance-synapse search space.

## Evidence status

Every initial range is labeled `engineering_prior`. These values are software search bounds, not universal biological intervals and not empirically fitted ranges. They must be replaced or narrowed by versioned cell-type-specific electrophysiology references before biological claims or production evolution.

`empirical` is an allowed evidence class for future specs, but callers must provide a source identifier and retain the underlying dataset/protocol outside this module. The label alone does not verify a source.

## Initial parameter family

The first search space covers AdEx membrane capacitance, leak conductance, slope factor, exponential threshold, spike cutoff and reset potential; adaptation coupling, adaptation time constant and spike adaptation; and excitatory/inhibitory conductance decay time constants.

Excitatory/inhibitory polarity is not evolvable here. It remains a structural invariant in the runtime. This avoids allowing a scalar mutation to silently turn inhibitory connections excitatory.

Cross-parameter constraints such as `spike_cutoff_mV > reset_potential_mV` are supplied through `validate_candidate=validate_adex_synapse_invariants`. The generic mutation engine intentionally does not guess model-specific relationships.

## Example

```python
from evolution.parameter_evolution import (
    ADAPTIVE_NEURAL_PARAMETER_SPECS,
    ParameterGenome,
    mutate_genome,
    validate_adex_synapse_invariants,
)

parent = ParameterGenome(
    values={
        "capacitance_pF": 200.0, "leak_conductance_nS": 10.0,
        "slope_factor_mV": 2.0, "exponential_threshold_mV": -50.0,
        "spike_cutoff_mV": 0.0, "reset_potential_mV": -65.0,
        "adaptation_coupling_nS": 2.0, "adaptation_time_constant_ms": 100.0,
        "spike_adaptation_pA": 20.0, "excitatory_decay_ms": 5.0,
        "inhibitory_decay_ms": 10.0,
    },
    schema_id="adex-conductance-v1",
    candidate_id="baseline",
)
proposal = mutate_genome(
    parent, ADAPTIVE_NEURAL_PARAMETER_SPECS,
    seed=20261220, mutation_rate=0.2,
    validate_candidate=validate_adex_synapse_invariants,
)
```

## Not implemented / not claimed

- No crossover, topology evolution, neurogenesis, or structural mutation.
- No empirical biological evaluator or cognitive task evaluator.
- No parameter-to-runtime adapter; proposals are data, not live model updates.
- No autonomous fitness scoring or selection.
- No proof that any parameter range is biologically valid.
- No claim that mutation improves efficiency, cognition, or biological fidelity.

The next prerequisite is a versioned evaluation protocol that measures physiology (firing rates, E/I balance, spike timing, stability and response curves) and task quality independently. Candidate selection must retain hard quality floors and Pareto trade-offs rather than optimize speed alone.