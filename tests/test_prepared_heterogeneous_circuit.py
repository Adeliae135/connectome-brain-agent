from dataclasses import replace

import pytest
import torch

from core.adaptive_dynamics import AdExParameters
from core.brain_state import BrainStateManager, BrainStateSnapshot
from core.heterogeneous_adex import HeterogeneousAdExConfiguration
from core.heterogeneous_adex_circuit import HeterogeneousCircuitConfiguration, HeterogeneousCircuitState, simulate_heterogeneous_circuit
from core.prepared_heterogeneous_circuit import PreparedFixedCircuit
from core.sparse_connectivity import SparseConnectivity
from core.synaptic_plasticity import PairSTDPParameters
from evaluation.heterogeneous_circuit_benchmark import workload


def config(dtype=torch.float64, empty=False):
    neurons = HeterogeneousAdExConfiguration(
        ("e", "i", "target"), (AdExParameters(), AdExParameters(capacitance_pF=100.), AdExParameters())
    )
    graph = SparseConnectivity(
        torch.tensor([] if empty else [0, 0, 1, 0, 1], dtype=torch.int64),
        torch.tensor([] if empty else [2, 2, 2, 1, 2], dtype=torch.int64),
        torch.tensor([] if empty else [.2, .4, .3, .5, .1], dtype=dtype),
        torch.tensor([] if empty else [False, False, True, False, True], dtype=torch.bool), 3, 3,
    )
    return HeterogeneousCircuitConfiguration(neurons, graph, () if empty else (1, 3, 3, 2, 1), .2)


def drive(dtype=torch.float64):
    x = torch.full((48, 2, 3), 350., dtype=dtype)
    x[:8, 0, :2] = 1e6
    return x


def equal(a, b):
    for field in ("voltage_mV", "adaptation_pA", "spikes", "excitatory_current_pA", "inhibitory_current_pA"):
        assert torch.equal(getattr(a, field), getattr(b, field))
    for field in ("pending_excitatory_nS", "pending_inhibitory_nS"):
        assert torch.equal(getattr(a.final_state, field), getattr(b.final_state, field))
    assert a.final_state.config_fingerprint == b.final_state.config_fingerprint


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("empty", [False, True])
def test_exact_reference_parity_and_reuse(dtype, empty):
    c = config(dtype, empty)
    x = drive(dtype)
    prepared = PreparedFixedCircuit(c)
    a = simulate_heterogeneous_circuit(c, x)
    equal(a, prepared.simulate(x))
    equal(a, prepared.simulate(x))


def test_checkpoint_cross_path_continuation(tmp_path):
    c = config()
    x = drive()
    a = simulate_heterogeneous_circuit(c, x)
    first = PreparedFixedCircuit(c).simulate(x[:2])
    mgr = BrainStateManager(tmp_path / "prepared")
    mgr.save(BrainStateSnapshot(sections=first.final_state.to_sections(c), logical_step=2, model_version="prepared-v1"))
    restored = HeterogeneousCircuitState.from_sections(mgr.load().sections, c, expected_logical_step=2)
    b = simulate_heterogeneous_circuit(c, x[2:], initial_state=restored)
    prepared_b = PreparedFixedCircuit(c).simulate(x[2:], initial_state=restored)
    equal(b, prepared_b)
    for field in ("voltage_mV", "adaptation_pA", "spikes", "excitatory_current_pA", "inhibitory_current_pA"):
        assert torch.equal(torch.cat((getattr(first, field), getattr(b, field))), getattr(a, field))


def test_graph_mutation_cannot_change_prepared_snapshot():
    c = config()
    x = drive()
    p = PreparedFixedCircuit(c)
    expected = p.simulate(x)
    c.connectivity.weights_nS.fill_(3.)
    equal(expected, p.simulate(x))
    incompatible = simulate_heterogeneous_circuit(c, x[:2]).final_state
    with pytest.raises(ValueError, match="configuration"):
        p.simulate(x[2:], initial_state=incompatible)


def test_rejects_nonfinite_and_plasticity_without_mutation():
    c = config()
    p = PreparedFixedCircuit(c)
    with pytest.raises(ValueError, match="fixed weights"):
        PreparedFixedCircuit(replace(c, plasticity_parameters=PairSTDPParameters()))
    x = drive()
    state = p.simulate(x[:1]).final_state
    before = state.pending_excitatory_nS.clone()
    corrupted = x[1:].clone()
    corrupted[8].fill_(float("nan"))
    with pytest.raises(ValueError, match="finite"):
        p.simulate(corrupted, initial_state=state)
    assert torch.equal(state.pending_excitatory_nS, before)


def test_rejects_intermediate_overflow_atomically():
    c = config(torch.float32)
    # Overflow a delayed conductance sum on target deliberately.
    g = replace(c.connectivity, weights_nS=torch.full((5,), torch.finfo(torch.float32).max))
    c = replace(c, connectivity=g)
    p = PreparedFixedCircuit(c)
    x = drive(torch.float32)
    state = p.simulate(x[:1]).final_state
    before = state.pending_excitatory_nS.clone()
    with pytest.raises(ValueError, match="non-finite|finite"):
        p.simulate(x[1:], initial_state=state)
    assert torch.equal(state.pending_excitatory_nS, before)


def test_cpu_benchmark_workload_matches_prepared():
    c, x = workload(128, 64, torch.device("cpu"))
    equal(simulate_heterogeneous_circuit(c, x), PreparedFixedCircuit(c).simulate(x))


def test_public_checkpoint_validation_still_rehashes_mutable_graph():
    c=config()
    p=PreparedFixedCircuit(c)
    state=p.simulate(drive()[:2]).final_state
    c.connectivity.weights_nS.add_(0.1)
    with pytest.raises(ValueError,match="configuration"):
        state.validate(c)
    # Prepared owns the original graph; the same checkpoint is still valid there.
    p.simulate(drive()[2:3],initial_state=state)


def test_private_graph_guard_distinguishes_signed_zero():
    c=config()
    c.connectivity.weights_nS[0]=0.
    p=PreparedFixedCircuit(c)
    p._config.connectivity.weights_nS[0]=-0.
    with pytest.raises(ValueError,match="static graph changed"):
        p.simulate(drive()[:1])
