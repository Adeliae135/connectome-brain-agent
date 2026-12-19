import pytest
import torch

from core.biological_circuit import (
    BiologicalCircuitSpec, BrainRegion, CellPolarity, CellPopulation,
    CircuitConnection, ConnectionEvidence, CorticalLayer, EvidenceClass, Species,
)
from core.biological_circuit_compiler import CircuitCompilationError, compile_biological_circuit


def evidence():
    return ConnectionEvidence(EvidenceClass.MEASURED, Species.MOUSE,
                              "observed population projection", "dataset", "v1", "r1")


def make_spec(probability=1.0, polarity=CellPolarity.EXCITATORY, include_inhibitory=False, source_polarity=CellPolarity.EXCITATORY):
    regions = (BrainRegion("v1", Species.MOUSE, "primary visual cortex"),)
    populations = [
        CellPopulation("l4", Species.MOUSE, "v1", "spiny_stellate",
                       source_polarity, "VISp", CorticalLayer.L4),
        CellPopulation("l23", Species.MOUSE, "v1", "pyramidal",
                       polarity, "VISp", CorticalLayer.L2_3),
    ]
    edges = [CircuitConnection("l4-l23", "l4", "l23", (evidence(),),
                               connection_probability=probability, weight_nS=0.4, delay_ms=1.2)]
    if include_inhibitory:
        populations.append(CellPopulation("l4_inh", Species.MOUSE, "v1", "interneuron",
                                          CellPolarity.INHIBITORY, "VISp", CorticalLayer.L4))
        edges.append(CircuitConnection("inh-l23", "l4_inh", "l23", (evidence(),),
                                       connection_probability=1.0, weight_nS=0.2, delay_ms=0.8))
    return BiologicalCircuitSpec("mouse-v1-pilot", Species.MOUSE, regions,
                                 tuple(populations), tuple(edges))


def compile(spec, seed=17, sizes=None, **kwargs):
    return compile_biological_circuit(
        spec, population_sizes=sizes or {"l4": 4, "l23": 3, "l4_inh": 2},
        random_seed=seed, **kwargs
    )


def test_probability_one_compiles_all_cross_population_pairs():
    result = compile(make_spec())
    graph = result.connectivity
    assert graph.n_pre == graph.n_post == 7
    assert graph.edge_count == 12
    offsets = {population_id: (start, stop) for population_id, start, stop in result.population_offsets}
    l4_start, l4_stop = offsets["l4"]
    l23_start, l23_stop = offsets["l23"]
    assert torch.all((graph.pre_indices >= l4_start) & (graph.pre_indices < l4_stop))
    assert torch.all((graph.post_indices >= l23_start) & (graph.post_indices < l23_stop))
    assert torch.allclose(graph.weights_nS, torch.full((12,), 0.4))
    assert torch.allclose(result.edge_delays_ms, torch.full((12,), 1.2))
    assert set(result.edge_connection_ids) == {"l4-l23"}


def test_seed_makes_compilation_deterministic():
    spec = make_spec(probability=0.35)
    a, b = compile(spec, seed=91), compile(spec, seed=91)
    assert torch.equal(a.connectivity.pre_indices, b.connectivity.pre_indices)
    assert torch.equal(a.connectivity.post_indices, b.connectivity.post_indices)
    assert a.edge_connection_ids == b.edge_connection_ids
    assert a.source_fingerprint == spec.fingerprint


def test_inhibitory_class_comes_from_presynaptic_population():
    result = compile(make_spec(include_inhibitory=True))
    ids, mask = result.edge_connection_ids, result.connectivity.is_inhibitory
    exc_indices = torch.tensor([i for i, value in enumerate(ids) if value == "l4-l23"])
    inh_indices = torch.tensor([i for i, value in enumerate(ids) if value == "inh-l23"])
    assert not mask[exc_indices].any()
    assert mask[inh_indices].all()


def test_same_population_autapses_are_excluded():
    spec = BiologicalCircuitSpec(
        "recurrent", Species.MOUSE, (BrainRegion("v1", Species.MOUSE, "V1"),),
        (CellPopulation("p", Species.MOUSE, "v1", "pyramidal", CellPolarity.EXCITATORY),),
        (CircuitConnection("recurrent", "p", "p", (evidence(),),
                           connection_probability=1.0, weight_nS=0.1, delay_ms=1.0),)
    )
    result = compile(spec, sizes={"p": 5})
    assert result.connectivity.edge_count == 20
    assert not torch.any(result.connectivity.pre_indices == result.connectivity.post_indices)


def test_zero_probability_produces_empty_graph():
    result = compile(make_spec(probability=0.0))
    assert result.connectivity.edge_count == 0
    assert result.edge_delays_ms.shape == (0,)


@pytest.mark.parametrize("missing", ["connection_probability", "weight_nS", "delay_ms"])
def test_missing_parameters_are_not_guessed(missing):
    values = {"connection_probability": 1.0, "weight_nS": 0.1, "delay_ms": 1.0}
    values[missing] = None
    spec = BiologicalCircuitSpec(
        "incomplete", Species.MOUSE, (BrainRegion("v1", Species.MOUSE, "V1"),),
        (CellPopulation("a", Species.MOUSE, "v1", "pyramidal", CellPolarity.EXCITATORY),
         CellPopulation("b", Species.MOUSE, "v1", "pyramidal", CellPolarity.EXCITATORY)),
        (CircuitConnection("a-b", "a", "b", (evidence(),), **values),)
    )
    with pytest.raises(CircuitCompilationError):
        compile(spec, sizes={"a": 2, "b": 2})


def test_unknown_presynaptic_polarity_is_rejected():
    with pytest.raises(CircuitCompilationError, match="polarity is unknown"):
        compile(make_spec(source_polarity=CellPolarity.UNKNOWN))


def test_requires_population_sizes_and_candidate_bound():
    spec = make_spec()
    with pytest.raises(CircuitCompilationError, match="missing population size"):
        compile(spec, sizes={"l4": 4})
    with pytest.raises(CircuitCompilationError, match="candidate pair limit"):
        compile(spec, max_candidate_pairs=2)


def test_rejects_invalid_seed_and_dtype():
    spec = make_spec()
    with pytest.raises(CircuitCompilationError, match="random_seed"):
        compile_biological_circuit(spec, population_sizes={"l4": 4, "l23": 3},
                                   random_seed=True)
    with pytest.raises(CircuitCompilationError, match="floating-point"):
        compile_biological_circuit(spec, population_sizes={"l4": 4, "l23": 3},
                                   random_seed=1, dtype=torch.int64)
