"""Exact cohort sharing correctness, activity count, and restored boundaries."""
from dataclasses import replace

import pytest
import torch

from core.heterogeneous_adex_circuit import HeterogeneousCircuitState
from core.prepared_heterogeneous_circuit import PreparedFixedCircuit
from evaluation.heterogeneous_circuit_benchmark import workload, _assert_sections
from evaluation.quiescent_cohort_adex import CohortFixedCircuit
from evaluation.quiescent_cohort_benchmark import run


@pytest.fixture(params=["cpu", "mps"])
def device(request):
    value = request.param
    if value == "mps" and not torch.backends.mps.is_available():
        pytest.skip("MPS unavailable")
    return torch.device(value)


def assert_trace(cfg, a, b):
    for name in ("voltage_mV", "adaptation_pA", "excitatory_current_pA", "inhibitory_current_pA"):
        torch.testing.assert_close(getattr(a, name), getattr(b, name), rtol=0, atol=0)
    assert torch.equal(a.spikes, b.spikes)
    _assert_sections(a.final_state.to_sections(cfg), b.final_state.to_sections(cfg), rtol=0, atol=0)


def test_common_current_and_arrival_wake(device):
    cfg, drive = workload(64, 16, device)
    drive.fill_(50.)
    drive[0, 0, 7] = 100000.
    drive[3, 0, 18] = -600.
    drive[9, 0, 5] = 100000.
    a = PreparedFixedCircuit(cfg, projection_mode="fused_active_csr_i32")
    b = CohortFixedCircuit(cfg, background_current_pA=50.)
    ref, out = a.simulate(drive), b.simulate(drive)
    assert_trace(cfg, ref, out)
    assert b.cohort_dynamics.cohorts == 5
    assert b.last_evaluated_counts[0] == 6
    assert 6 < max(b.last_evaluated_counts) <= 64
    assert out.spikes.any()


def test_autonomous_background_spikes_not_suppressed(device):
    cfg, drive = workload(32, 8, device)
    drive.fill_(100000.)
    a = PreparedFixedCircuit(cfg, projection_mode="fused_active_csr_i32")
    b = CohortFixedCircuit(cfg, background_current_pA=100000.)
    lhs, rhs = a.simulate(drive), b.simulate(drive)
    assert_trace(cfg, lhs, rhs)
    assert rhs.spikes[0].all()
    assert b.last_evaluated_counts[0] == 5


def test_arbitrary_native_checkpoint_and_unexpected_input(device):
    cfg, drive = workload(64, 16, device)
    a = PreparedFixedCircuit(cfg, projection_mode="fused_active_csr_i32")
    b = CohortFixedCircuit(cfg, background_current_pA=50.)
    prior = a.simulate(drive[:5]).final_state
    restored = HeterogeneousCircuitState.from_sections(prior.to_sections(cfg), cfg,
                                                      expected_logical_step=5)
    # Completely wrong declared baseline must transparently wake all cells.
    suffix = torch.full_like(drive[5:], -23.)
    lhs = a.simulate(suffix, initial_state=prior)
    rhs = b.simulate(suffix, initial_state=restored)
    assert_trace(cfg, lhs, rhs)
    assert b.last_evaluated_counts == (64,) * len(suffix)


def test_unique_parameter_diversity_dense_fallback(device):
    cfg, drive = workload(32, 4, device)
    neurons = replace(cfg.neurons, parameters=tuple(
        replace(p, capacitance_pF=100.+i) for i,p in enumerate(cfg.neurons.parameters)))
    cfg = replace(cfg, neurons=neurons)
    drive.fill_(50.)
    a = PreparedFixedCircuit(cfg, projection_mode="fused_active_csr_i32")
    b = CohortFixedCircuit(cfg, background_current_pA=50.)
    assert_trace(cfg, a.simulate(drive), b.simulate(drive))
    assert b.last_evaluated_counts == (32,) * 4


def test_batch_and_learning_contract(device):
    cfg, drive = workload(16, 4, device)
    b = CohortFixedCircuit(cfg)
    with pytest.raises(ValueError, match="batch one"):
        b.simulate(drive.expand(-1, 2, -1).clone())
    with pytest.raises(ValueError):
        CohortFixedCircuit(cfg, background_current_pA=float("nan"))


def test_report_smoke(device):
    q = run(device, sizes=(64,), chunks=(8,), runs=1)
    assert len(q["rows"]) == 2
    for row in q["rows"]:
        assert len(row["evaluated_neuron_counts"]) == 16
        assert 0 < row["evaluated_fraction"] <= 1
        assert row["parity"]["cohort_neuron"]["spike_mismatches"] == 0
        assert row["parity"]["cohort_neuron"]["restored_continuation"] == "passed"
        assert row["timing"]["cohort_neuron"]["steps_s"] > 0
