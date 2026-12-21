import json
import pytest

from core.biological_circuit import (
    BIOLOGICAL_CIRCUIT_SCHEMA_VERSION, BiologicalCircuitError,
    BiologicalCircuitSpec, BrainRegion, CellPolarity, CellPopulation,
    CircuitConnection, ConnectionEvidence, CorticalLayer, EvidenceClass, Species,
)


def evidence(species=Species.MOUSE):
    return ConnectionEvidence(EvidenceClass.MEASURED, species, "observed edge",
                              "microns", "v1", "edge-1")


def make_spec(reverse=False):
    regions = (
        BrainRegion("v1", Species.MOUSE, "primary visual cortex", "cortex"),
        BrainRegion("cortex", Species.MOUSE, "cerebral cortex"),
    )
    populations = (
        CellPopulation("l4_exc", Species.MOUSE, "v1", "spiny_stellate",
                       CellPolarity.EXCITATORY, "VISp", CorticalLayer.L4,
                       evidence=(evidence(),)),
        CellPopulation("l23_pyr", Species.MOUSE, "v1", "pyramidal",
                       CellPolarity.EXCITATORY, "VISp", CorticalLayer.L2_3),
    )
    edge = CircuitConnection("l4-l23", "l4_exc", "l23_pyr", (evidence(),),
                             connection_probability=0.25, delay_ms=1.5)
    if reverse:
        regions, populations = tuple(reversed(regions)), tuple(reversed(populations))
    return BiologicalCircuitSpec("mouse-v1", Species.MOUSE, regions, populations,
                                  (edge,), dataset_manifest=("microns-v1", "allen-subset"))


def test_schema_serializes_and_fingerprints_deterministically():
    a, b = make_spec(), make_spec(reverse=True)
    assert a.to_json() == b.to_json()
    assert a.fingerprint == b.fingerprint
    payload = json.loads(a.to_json())
    assert payload["schema_version"] == BIOLOGICAL_CIRCUIT_SCHEMA_VERSION
    assert payload["populations"][0]["cortical_layer"] == "L2/3"


def test_unknown_biology_remains_unknown():
    cell = CellPopulation("unknown", Species.MOUSE, "v1", "unclassified")
    assert cell.polarity is CellPolarity.UNKNOWN
    assert cell.cortical_layer is None


@pytest.mark.parametrize("kind", ["region", "population", "connection"])
def test_rejects_duplicate_identifiers(kind):
    spec = make_spec()
    if kind == "region":
        args = (spec.regions + (spec.regions[0],), spec.populations, spec.connections)
    elif kind == "population":
        args = (spec.regions, spec.populations + (spec.populations[0],), spec.connections)
    else:
        args = (spec.regions, spec.populations, spec.connections + (spec.connections[0],))
    with pytest.raises(BiologicalCircuitError, match="duplicate"):
        BiologicalCircuitSpec("bad", Species.MOUSE, *args)


def test_rejects_species_mixing_in_regions_and_populations():
    spec = make_spec()
    with pytest.raises(BiologicalCircuitError, match="region species"):
        BiologicalCircuitSpec("bad", Species.MOUSE,
            spec.regions + (BrainRegion("human", Species.HUMAN, "human cortex"),),
            spec.populations, spec.connections)
    human_cell = CellPopulation("human-cell", Species.HUMAN, "v1", "pyramidal")
    with pytest.raises(BiologicalCircuitError, match="population species"):
        BiologicalCircuitSpec("bad", Species.MOUSE, spec.regions,
                              spec.populations + (human_cell,), spec.connections)


def test_rejects_evidence_from_incompatible_species():
    spec = make_spec()
    edge = CircuitConnection("bad", "l4_exc", "l23_pyr",
        (evidence(Species.HUMAN),))
    with pytest.raises(BiologicalCircuitError, match="evidence species"):
        BiologicalCircuitSpec("bad", Species.MOUSE, spec.regions, spec.populations, (edge,))


def test_rejects_bad_region_hierarchy_and_population_reference():
    with pytest.raises(BiologicalCircuitError, match="parent does not exist"):
        BiologicalCircuitSpec("bad", Species.MOUSE,
            (BrainRegion("v1", Species.MOUSE, "V1", "missing"),), (), ())
    cell = CellPopulation("cell", Species.MOUSE, "missing", "pyramidal")
    with pytest.raises(BiologicalCircuitError, match="unknown brain region"):
        BiologicalCircuitSpec("bad", Species.MOUSE,
            (BrainRegion("cortex", Species.MOUSE, "cortex"),), (cell,), ())


def test_rejects_missing_connection_endpoint():
    spec = make_spec()
    edge = CircuitConnection("bad", "missing", "l23_pyr", (evidence(),))
    with pytest.raises(BiologicalCircuitError, match="unknown population"):
        BiologicalCircuitSpec("bad", Species.MOUSE, spec.regions, spec.populations, (edge,))


def test_measured_and_derived_evidence_require_traceability():
    with pytest.raises(BiologicalCircuitError, match="dataset_id"):
        ConnectionEvidence(EvidenceClass.MEASURED, Species.MOUSE, "measured")
    with pytest.raises(BiologicalCircuitError, match="transformation"):
        ConnectionEvidence(EvidenceClass.DERIVED, Species.MOUSE, "derived",
                           "dataset", "v1", "record")


def test_assumptions_and_unknowns_can_be_explicit():
    unknown = ConnectionEvidence(EvidenceClass.UNKNOWN, Species.UNKNOWN, "not known")
    assumption = ConnectionEvidence(EvidenceClass.MODEL_ASSUMPTION, Species.MOUSE,
                                    "temporary model parameter")
    assert unknown.dataset_id is None and assumption.record_id is None


@pytest.mark.parametrize("kwargs, message", [
    ({"connection_probability": 1.1}, "between 0 and 1"),
    ({"weight_nS": float("nan")}, "finite and non-negative"),
    ({"delay_ms": -1.0}, "finite and non-negative"),
    ({"synapse_count": -1}, "non-negative integer"),
])
def test_rejects_invalid_connection_quantities(kwargs, message):
    with pytest.raises(BiologicalCircuitError, match=message):
        CircuitConnection("bad", "a", "b", (evidence(),), **kwargs)


def test_rejects_unknown_schema_version():
    with pytest.raises(BiologicalCircuitError, match="unsupported circuit schema"):
        BiologicalCircuitSpec("bad", Species.MOUSE,
            (BrainRegion("cortex", Species.MOUSE, "cortex"),), (), (),
            schema_version=999)
