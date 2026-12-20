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
        ParameterSpec("reset", "mV", -20.0, -5.0, 0.01, "engineering_prior", "test prior"),
        ParameterSpec("cutoff", "mV", -30.0, 0.0, 0.01, "engineering_prior", "test prior"),
    )
    parent = ParameterGenome(
        values={"reset": -10.0, "cutoff": -20.0},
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



def test_unbounded_parameter_spec_allows_finite_values_without_artificial_limits():
    spec = ParameterSpec(
        name="unbounded_gain",
        unit="unitless",
        lower=None,
        upper=None,
        mutation_sigma=10.0,
        evidence_class="engineering_prior",
        evidence_source="unbounded evolution test",
    )
    parent = ParameterGenome(
        values={"unbounded_gain": 1000.0},
        schema_id="unbounded-v1",
    )

    child = mutate_genome(
        parent, (spec,), seed=123, mutation_rate=1.0, sigma_scale=10.0
    )

    assert child.genome.values["unbounded_gain"] != parent.values["unbounded_gain"]
    assert abs(child.genome.values["unbounded_gain"]) > 100.0


def test_one_sided_parameter_bounds_reflect_without_creating_an_opposite_ceiling():
    lower_bounded = ParameterSpec(
        "positive", "unitless", 0.0, None, 5.0,
        "engineering_prior", "one-sided positivity constraint",
    )
    upper_bounded = ParameterSpec(
        "negative", "unitless", None, 0.0, 5.0,
        "engineering_prior", "one-sided upper constraint",
    )
    parent = ParameterGenome(
        values={"positive": 1.0, "negative": -1.0},
        schema_id="one-sided-v1",
    )

    child = mutate_genome(
        parent, (lower_bounded, upper_bounded), seed=8,
        mutation_rate=1.0, sigma_scale=10.0,
    )

    assert child.genome.values["positive"] >= 0.0
    assert child.genome.values["negative"] <= 0.0
    assert child.genome.values["positive"] > 1.0
    assert child.genome.values["negative"] < -1.0


@pytest.mark.parametrize(
    "lower,upper",
    [(None, None), (0.0, None), (None, 1.0), (-1.0, 1.0)],
)
def test_parameter_spec_accepts_finite_optional_bounds(lower, upper):
    spec = ParameterSpec(
        "x", "unitless", lower, upper, 0.1,
        "engineering_prior", "optional bound test",
    )
    assert spec.lower == lower
    assert spec.upper == upper
