import pytest

from evolution.parameter_evolution import (
    ADAPTIVE_NEURAL_PARAMETER_SPECS,
    ParameterGenome,
    ParameterSpec,
    mutate_genome,
    validate_adex_synapse_invariants,
    validate_genome,
)


def _genome():
    return ParameterGenome(
        values={
            "capacitance_pF": 200.0,
            "leak_conductance_nS": 10.0,
            "slope_factor_mV": 2.0,
            "exponential_threshold_mV": -50.0,
            "spike_cutoff_mV": 0.0,
            "reset_potential_mV": -65.0,
            "adaptation_coupling_nS": 2.0,
            "adaptation_time_constant_ms": 100.0,
            "spike_adaptation_pA": 20.0,
            "excitatory_decay_ms": 5.0,
            "inhibitory_decay_ms": 10.0,
        },
        schema_id="adex-conductance-v1",
        candidate_id="parent-0",
    )


def test_parameter_specs_require_provenance_and_valid_ranges():
    with pytest.raises(ValueError, match="evidence_source"):
        ParameterSpec("tau", "ms", 1.0, 10.0, 0.1, "engineering_prior", "")
    with pytest.raises(ValueError, match="below"):
        ParameterSpec("tau", "ms", 10.0, 1.0, 0.1, "engineering_prior", "test")


def test_genome_is_immutable_and_exact_schema_is_enforced():
    genome = _genome()
    with pytest.raises(TypeError):
        genome.values["capacitance_pF"] = 250.0
    validate_genome(genome, ADAPTIVE_NEURAL_PARAMETER_SPECS)

    incomplete = ParameterGenome(
        values={"capacitance_pF": 200.0},
        schema_id="adex-conductance-v1",
    )
    with pytest.raises(ValueError, match="schema mismatch"):
        validate_genome(incomplete, ADAPTIVE_NEURAL_PARAMETER_SPECS)


def test_seeded_mutation_is_reproducible_and_preserves_bounds():
    parent = _genome()
    first = mutate_genome(
        parent, ADAPTIVE_NEURAL_PARAMETER_SPECS,
        seed=1234, mutation_rate=1.0, candidate_id="child-a",
        validate_candidate=validate_adex_synapse_invariants,
    )
    second = mutate_genome(
        parent, ADAPTIVE_NEURAL_PARAMETER_SPECS,
        seed=1234, mutation_rate=1.0, candidate_id="child-b",
        validate_candidate=validate_adex_synapse_invariants,
    )
    assert dict(first.genome.values) == dict(second.genome.values)
    assert first.genome.generation == 1
    assert first.genome.parent_id == "parent-0"
    assert len(first.mutated_parameters) == len(ADAPTIVE_NEURAL_PARAMETER_SPECS)
    validate_genome(first.genome, ADAPTIVE_NEURAL_PARAMETER_SPECS)
    validate_adex_synapse_invariants(first.genome)


def test_zero_mutation_rate_preserves_all_parameters():
    parent = _genome()
    result = mutate_genome(
        parent, ADAPTIVE_NEURAL_PARAMETER_SPECS,
        seed=7, mutation_rate=0.0,
    )
    assert dict(result.genome.values) == dict(parent.values)
    assert result.mutated_parameters == ()
    assert set(result.unchanged_parameters) == set(parent.values)


def test_mutation_rejects_invalid_controls_and_coupled_constraints():
    with pytest.raises(ValueError, match="mutation_rate"):
        mutate_genome(_genome(), ADAPTIVE_NEURAL_PARAMETER_SPECS, seed=1, mutation_rate=2.0)

    specs = (
        ParameterSpec("reset", "mV", -80.0, -40.0, 0.01, "engineering_prior", "test prior"),
        ParameterSpec("cutoff", "mV", -10.0, 10.0, 0.01, "engineering_prior", "test prior"),
    )
    parent = ParameterGenome(
        values={"reset": -60.0, "cutoff": -70.0},
        schema_id="coupled-test",
    )

    def invalid_if_cutoff_not_above_reset(candidate):
        if candidate.values["cutoff"] <= candidate.values["reset"]:
            raise ValueError("cutoff must exceed reset")

    # The validator is always run, including when no scalar is mutated.
    with pytest.raises(ValueError, match="cutoff must exceed reset"):
        mutate_genome(
            parent, specs, seed=1, mutation_rate=0.0,
            validate_candidate=invalid_if_cutoff_not_above_reset,
        )


def test_adex_cross_parameter_invariants_are_explicit():
    values = dict(_genome().values)
    values["spike_cutoff_mV"] = -70.0
    invalid = ParameterGenome(values=values, schema_id="adex-conductance-v1")
    with pytest.raises(ValueError, match="spike cutoff"):
        validate_adex_synapse_invariants(invalid)
