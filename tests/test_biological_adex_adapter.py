from dataclasses import replace

import pytest
import torch

from core.adaptive_dynamics import AdExParameters
from core.biological_adex_adapter import AdExCellAssignment, compile_biological_adex
from core.biological_circuit import (
    BiologicalCircuitSpec, BrainRegion, CellPolarity, CellPopulation, CircuitConnection,
    ConnectionEvidence, EvidenceClass, Species,
)
from core.heterogeneous_adex_circuit import HeterogeneousCircuitState, simulate_heterogeneous_circuit


def make_spec(delay=1.2, probability=1., description="synthetic population projection"):
    regions = (BrainRegion("v1", Species.MOUSE, "VISp"),)
    pops = (
        CellPopulation("target", Species.MOUSE, "v1", "pyramidal", CellPolarity.EXCITATORY),
        CellPopulation("inh", Species.MOUSE, "v1", "interneuron", CellPolarity.INHIBITORY),
        CellPopulation("exc", Species.MOUSE, "v1", "spiny", CellPolarity.EXCITATORY),
    )
    evidence = (ConnectionEvidence(EvidenceClass.MODEL_ASSUMPTION, Species.MOUSE, description),)
    edges = (
        CircuitConnection("exc-target", "exc", "target", evidence, connection_probability=probability,
                          weight_nS=2., delay_ms=delay),
        CircuitConnection("inh-target", "inh", "target", evidence, connection_probability=probability,
                          weight_nS=3., delay_ms=.4),
    )
    return BiologicalCircuitSpec("synthetic-v1", Species.MOUSE, regions, pops, edges)


def assignments():
    basis = ConnectionEvidence(EvidenceClass.MODEL_ASSUMPTION, Species.MOUSE, "explicit engineering fixture")
    return {
        "target": (AdExCellAssignment("target-z", AdExParameters(), basis),),
        "inh": (AdExCellAssignment("inh-x", AdExParameters(capacitance_pF=100.), basis),),
        "exc": (AdExCellAssignment("exc-b", AdExParameters(capacitance_pF=120.), basis),
                AdExCellAssignment("exc-a", AdExParameters(capacitance_pF=180.), basis)),
    }


def compile(spec=None, records=None, seed=11, **kwargs):
    return compile_biological_adex(
        spec if spec is not None else make_spec(), assignments=records if records is not None else assignments(),
        random_seed=seed, dt_ms=.2, **kwargs,
    )


def test_binding_explicit_order_and_provenance():
    spec = make_spec()
    a = compile(spec)
    assert a.runtime.neurons.neuron_ids == ("exc-b", "exc-a", "inh-x", "target-z")
    assert tuple(p.capacitance_pF for p in a.runtime.neurons.parameters) == (120., 180., 100., 200.)
    assert a.compiled.population_offsets == (("exc", 0, 2), ("inh", 2, 3), ("target", 3, 4))
    assert a.compiled.source_fingerprint == spec.fingerprint
    assert a.compiled.topology_kind == "sampled_from_population_probability"
    assert a.node_identity_kind == "caller_assigned_engineering_id"
    assert a.runtime.delay_steps == (6, 6, 2)
    assert a.compiled.edge_connection_ids == ("exc-target", "exc-target", "inh-target")
    assert a.runtime.connectivity.is_inhibitory.tolist() == [False, False, True]
    assert a.runtime.fingerprint() == compile(spec, records=dict(reversed(list(assignments().items())))).runtime.fingerprint()


def test_connected_arrival_from_compiled_graph():
    a = compile()
    drive = torch.zeros(10, 1, 4)
    drive[0, 0, :3] = 1e6
    trace = simulate_heterogeneous_circuit(a.runtime, drive)
    assert trace.spikes[0, 0, :3].all()
    assert trace.inhibitory_current_pA[:2, 0, 3].count_nonzero() == 0
    assert trace.inhibitory_current_pA[2, 0, 3].item() == pytest.approx(
        3. * (-75. - trace.voltage_mV[1, 0, 3].item())
    )
    assert trace.excitatory_current_pA[:6, 0, 3].count_nonzero() == 0
    assert trace.excitatory_current_pA[6, 0, 3].item() == pytest.approx(
        4. * -trace.voltage_mV[5, 0, 3].item()
    )
    part = simulate_heterogeneous_circuit(a.runtime, drive[:1])
    recovered = HeterogeneousCircuitState.from_sections(part.final_state.to_sections(a.runtime), a.runtime,
                                                       expected_logical_step=1)
    rest = simulate_heterogeneous_circuit(a.runtime, drive[1:], initial_state=recovered)
    assert torch.equal(torch.cat((part.voltage_mV, rest.voltage_mV)), trace.voltage_mV)
    assert torch.equal(torch.cat((part.spikes, rest.spikes)), trace.spikes)


@pytest.mark.parametrize("change", ["source", "seed", "basis", "order"])
def test_binding_changes_invalidate_checkpoints_even_if_graph_same(change):
    a = compile()
    records = assignments()
    if change == "source":
        b = compile(make_spec(description="changed anatomical evidence"))
    elif change == "seed":
        b = compile(seed=12)
    elif change == "basis":
        c = records["exc"][0]
        records["exc"] = (replace(c, parameter_evidence=replace(c.parameter_evidence, description="changed prior")),
                          records["exc"][1])
        b = compile(records=records)
    else:
        records["exc"] = records["exc"][::-1]
        b = compile(records=records)
    # Probability one ensures topology and weights are the same.
    assert torch.equal(a.runtime.connectivity.pre_indices, b.runtime.connectivity.pre_indices)
    assert a.runtime.fingerprint() != b.runtime.fingerprint()
    current = torch.zeros(2, 1, 4)
    state = simulate_heterogeneous_circuit(a.runtime, current).final_state
    with pytest.raises(ValueError, match="configuration"):
        HeterogeneousCircuitState.from_sections(state.to_sections(a.runtime), b.runtime)
    with pytest.raises(ValueError, match="configuration"):
        simulate_heterogeneous_circuit(b.runtime, current, initial_state=state)


@pytest.mark.parametrize("delay", [0., .3, 1.2000001, None])
def test_delay_not_guessed_or_rounded(delay):
    with pytest.raises(ValueError, match="delay"):
        compile(make_spec(delay=delay))


@pytest.mark.parametrize("change", ["missing", "extra", "duplicate", "species", "empty"])
def test_invalid_neuron_assignments_rejected(change):
    records = assignments()
    if change == "missing":
        records.pop("inh")
    elif change == "extra":
        records["absent"] = records["inh"]
    elif change == "duplicate":
        records["inh"] = (replace(records["inh"][0], neuron_id="exc-a"),)
    elif change == "species":
        c = records["inh"][0]
        records["inh"] = (replace(c, parameter_evidence=replace(c.parameter_evidence, species=Species.HUMAN)),)
    else:
        records["inh"] = ()
    with pytest.raises(ValueError):
        compile(records=records)


def test_empirical_candidate_is_not_silently_promoted():
    with pytest.raises(ValueError, match="engineering parameter assumptions"):
        AdExCellAssignment("cell", AdExParameters(),
                           ConnectionEvidence(EvidenceClass.MEASURED, Species.MOUSE, "candidate", "d", "v", "r"))


def test_zero_probability_still_binds_node_identity():
    a = compile(make_spec(probability=0.))
    assert len(a.runtime.neurons.neuron_ids) == 4
    assert a.runtime.connectivity.edge_count == 0
    assert a.runtime.delay_steps == ()
    trace = simulate_heterogeneous_circuit(a.runtime, torch.zeros(2, 1, 4))
    assert not trace.spikes.any()


def test_unbound_fingerprint_compatible_with_original_schema():
    import hashlib
    import json
    from dataclasses import asdict

    c = replace(compile().runtime, provenance_fingerprint=None)
    g = c.connectivity
    original = {
        "model": "heterogeneous-adex-fixed-delay-v1",
        "neurons": c.neurons.fingerprint(dt_ms=c.dt_ms, substeps=c.substeps),
        "conductance": asdict(c.conductance),
        "dtype": str(g.dtype),
        "pre": g.pre_indices.tolist(),
        "post": g.post_indices.tolist(),
        "inhibitory": g.is_inhibitory.tolist(),
        "weights_nS": g.weights_nS.tolist(),
        "delay_steps": c.delay_steps,
    }
    expected = hashlib.sha256(json.dumps(original, sort_keys=True, separators=(",", ":"),
                                         allow_nan=False).encode()).hexdigest()
    assert c.fingerprint() == expected
    with pytest.raises(ValueError, match="SHA-256"):
        replace(c, provenance_fingerprint="not-a-digest")
