import pytest

from core.biological_circuit import (
    BiologicalCircuitSpec, BrainRegion, CellPolarity, CellPopulation,
    ConnectionEvidence, CorticalLayer, EvidenceClass, Species,
)
from core.laminar_connectivity import (
    LaminarProjectionRule, LaminarProjectionRuleSet, LaminarRuleError,
    expand_laminar_projection_rules,
)


def evidence(kind=EvidenceClass.MODEL_ASSUMPTION):
    return ConnectionEvidence(kind, Species.MOUSE, "test fixture only; not empirical biology",
                              "fixture" if kind in (EvidenceClass.MEASURED, EvidenceClass.DERIVED) else None,
                              "1" if kind in (EvidenceClass.MEASURED, EvidenceClass.DERIVED) else None,
                              "record" if kind in (EvidenceClass.MEASURED, EvidenceClass.DERIVED) else None,
                              "fixture transform" if kind is EvidenceClass.DERIVED else None)


def spec():
    regions = (BrainRegion("v1", Species.MOUSE, "primary visual cortex"),)
    populations = (
        CellPopulation("l4a", Species.MOUSE, "v1", "stellate",
                       CellPolarity.EXCITATORY, "VISp", CorticalLayer.L4),
        CellPopulation("l4b", Species.MOUSE, "v1", "stellate",
                       CellPolarity.EXCITATORY, "VISp", CorticalLayer.L4),
        CellPopulation("l23p", Species.MOUSE, "v1", "pyramidal",
                       CellPolarity.EXCITATORY, "VISp", CorticalLayer.L2_3),
        CellPopulation("l23i", Species.MOUSE, "v1", "interneuron",
                       CellPolarity.INHIBITORY, "VISp", CorticalLayer.L2_3),
        CellPopulation("l5p", Species.MOUSE, "v1", "pyramidal",
                       CellPolarity.EXCITATORY, "VISp", CorticalLayer.L5),
    )
    return BiologicalCircuitSpec("test-v1", Species.MOUSE, regions, populations, ())


def rule(**overrides):
    values = dict(
        rule_id="l4-to-l23", species=Species.MOUSE,
        source_layer=CorticalLayer.L4, target_layer=CorticalLayer.L2_3,
        connection_probability=0.2, weight_nS=0.3, delay_ms=1.0,
        evidence=(evidence(),), source_area="VISp", target_area="VISp",
        source_cell_class=None, target_cell_class="pyramidal",
    )
    values.update(overrides)
    return LaminarProjectionRule(**values)


def test_expands_rule_to_all_matching_population_pairs_and_keeps_provenance():
    original = spec()
    rules = LaminarProjectionRuleSet("fixture-rules", Species.MOUSE, (rule(),))
    expanded = expand_laminar_projection_rules(original, rules)
    assert len(expanded.connections) == 2
    assert {edge.pre_population_id for edge in expanded.connections} == {"l4a", "l4b"}
    assert {edge.post_population_id for edge in expanded.connections} == {"l23p"}
    assert all(edge.connection_probability == 0.2 for edge in expanded.connections)
    assert all(edge.evidence == rules.rules[0].evidence for edge in expanded.connections)
    assert expanded.dataset_manifest == ()


def test_cell_class_filter_limits_target_population():
    expanded = expand_laminar_projection_rules(
        spec(), LaminarProjectionRuleSet("r", Species.MOUSE,
            (rule(target_cell_class="interneuron"),))
    )
    assert len(expanded.connections) == 2
    assert {edge.post_population_id for edge in expanded.connections} == {"l23i"}


def test_rule_expansion_is_deterministic_and_does_not_mutate_source():
    original = spec()
    rules = LaminarProjectionRuleSet("r", Species.MOUSE, (rule(),))
    a = expand_laminar_projection_rules(original, rules)
    b = expand_laminar_projection_rules(original, rules)
    assert a.to_json() == b.to_json()
    assert original.connections == ()


def test_unmatched_rule_fails_by_default_but_can_be_skipped_explicitly():
    rules = LaminarProjectionRuleSet("r", Species.MOUSE, (
        rule(source_layer=CorticalLayer.L1),
    ))
    with pytest.raises(LaminarRuleError, match="matched no"):
        expand_laminar_projection_rules(spec(), rules)
    result = expand_laminar_projection_rules(spec(), rules, require_match=False)
    assert result.connections == ()


def test_rejects_species_mismatch():
    rules = LaminarProjectionRuleSet("human", Species.HUMAN, ())
    with pytest.raises(LaminarRuleError, match="species"):
        expand_laminar_projection_rules(spec(), rules)


def test_rule_set_fingerprint_is_order_independent():
    a = rule(rule_id="a")
    b = rule(rule_id="b", source_layer=CorticalLayer.L5)
    first = LaminarProjectionRuleSet("r", Species.MOUSE, (a, b))
    second = LaminarProjectionRuleSet("r", Species.MOUSE, (b, a))
    assert first.fingerprint == second.fingerprint


def test_rejects_duplicate_rule_ids_and_invalid_parameters():
    with pytest.raises(LaminarRuleError, match="duplicate"):
        LaminarProjectionRuleSet("r", Species.MOUSE, (rule(), rule()))
    with pytest.raises(LaminarRuleError, match="connection_probability"):
        rule(connection_probability=1.1)
    with pytest.raises(LaminarRuleError, match="weight_nS"):
        rule(weight_nS=-0.1)
    with pytest.raises(LaminarRuleError, match="evidence"):
        rule(evidence=())


def test_measured_evidence_requires_traceability_via_shared_contract():
    with pytest.raises(ValueError, match="dataset_id"):
        ConnectionEvidence(
            EvidenceClass.MEASURED, Species.MOUSE,
            "measured evidence without dataset provenance",
        )
