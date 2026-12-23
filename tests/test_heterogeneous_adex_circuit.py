from dataclasses import replace

import pytest
import torch

from core.adaptive_dynamics import AdExParameters
from core.brain_state import BrainStateManager, BrainStateSnapshot
from core.heterogeneous_adex import HeterogeneousAdExConfiguration, HeterogeneousAdExNeuron
from core.heterogeneous_adex_circuit import (
    HeterogeneousCircuitConfiguration, HeterogeneousCircuitState, SECTION,
    simulate_heterogeneous_circuit,
)
from core.sparse_connectivity import SparseConnectivity


def config(empty=False):
    n = HeterogeneousAdExConfiguration(
        ("exc", "inh", "target"),
        (AdExParameters(), AdExParameters(capacitance_pF=100.), AdExParameters(leak_conductance_nS=7.)),
    )
    graph = SparseConnectivity(
        torch.tensor([] if empty else [0, 1, 0], dtype=torch.int64),
        torch.tensor([] if empty else [2, 2, 1], dtype=torch.int64),
        torch.tensor([] if empty else [2., 3., 1.], dtype=torch.float64),
        torch.tensor([] if empty else [False, True, False], dtype=torch.bool), 3, 3,
    )
    return HeterogeneousCircuitConfiguration(n, graph, () if empty else (1, 3, 2), .2)


def impulse():
    current = torch.zeros(8, 2, 3, dtype=torch.float64)
    current[0, 0, :2] = 1e6
    return current


def test_explicit_delays_polarity_and_batch_isolation():
    c = config()
    trace = simulate_heterogeneous_circuit(c, impulse())
    assert trace.spikes[0, 0, :2].all()
    assert not trace.spikes[:, 1].any()
    assert torch.equal(trace.excitatory_current_pA[0], torch.zeros(2, 3, dtype=torch.float64))
    assert trace.excitatory_current_pA[1, 0, 2] == pytest.approx(2. * -trace.voltage_mV[0, 0, 2].item())
    assert trace.excitatory_current_pA[1, 0, 1] == 0
    assert trace.excitatory_current_pA[2, 0, 1] > 0
    assert torch.count_nonzero(trace.inhibitory_current_pA[:3]) == 0
    assert trace.inhibitory_current_pA[3, 0, 2] == pytest.approx(
        3. * (-75. - trace.voltage_mV[2, 0, 2].item())
    )
    assert trace.inhibitory_current_pA[3, 0, 2] < 0
    assert torch.count_nonzero(trace.excitatory_current_pA[:, 1]) == 0
    assert torch.count_nonzero(trace.inhibitory_current_pA[:, 1]) == 0


def test_empty_graph_matches_independent_neurons():
    c = config(empty=True)
    current = torch.full((60, 2, 3), 400., dtype=torch.float64)
    connected = simulate_heterogeneous_circuit(c, current)
    independent = HeterogeneousAdExNeuron(c.neurons).simulate(current, dt_ms=c.dt_ms)
    for field in ("voltage_mV", "adaptation_pA", "spikes"):
        assert torch.equal(getattr(connected, field), getattr(independent, field))


@pytest.mark.parametrize("split", [1, 2, 4, 17])
def test_disk_resume_preserves_pending_events_and_trace(tmp_path, split):
    c = config()
    current = torch.full((50, 2, 3), 350., dtype=torch.float64)
    current[0, 0, :2] = 1e6
    full = simulate_heterogeneous_circuit(c, current)
    first = simulate_heterogeneous_circuit(c, current[:split])
    state = first.final_state
    if split == 1:
        assert state.pending_excitatory_nS.sum() > 0
        assert state.pending_inhibitory_nS.sum() > 0
    manager = BrainStateManager(tmp_path / "circuit")
    manager.save(BrainStateSnapshot(sections=state.to_sections(c), logical_step=split,
                                    model_version="heterogeneous-circuit-v1"))
    snap = manager.load()
    restored = HeterogeneousCircuitState.from_sections(snap.sections, c,
                                                       expected_logical_step=snap.logical_step)
    saved_queue = restored.pending_excitatory_nS.clone()
    second = simulate_heterogeneous_circuit(c, current[split:], initial_state=restored)
    for field in ("voltage_mV", "adaptation_pA", "spikes", "excitatory_current_pA", "inhibitory_current_pA"):
        assert torch.equal(torch.cat((getattr(first, field), getattr(second, field))), getattr(full, field))
    assert second.final_state.neuron.logical_step == 50
    assert torch.equal(second.final_state.pending_excitatory_nS, full.final_state.pending_excitatory_nS)
    assert torch.equal(second.final_state.pending_inhibitory_nS, full.final_state.pending_inhibitory_nS)
    assert torch.equal(restored.pending_excitatory_nS, saved_queue)


@pytest.mark.parametrize("field", ["delay", "weight", "polarity", "topology", "conductance"])
def test_rejects_changed_circuit(field):
    c = config()
    state = simulate_heterogeneous_circuit(c, impulse()[:1]).final_state
    sections = state.to_sections(c)
    g = c.connectivity
    if field == "delay":
        other = replace(c, delay_steps=(2, 3, 1))
    elif field == "weight":
        other = replace(c, connectivity=replace(g, weights_nS=g.weights_nS + 1))
    elif field == "polarity":
        other = replace(c, connectivity=replace(g, is_inhibitory=~g.is_inhibitory))
    elif field == "topology":
        other = replace(c, connectivity=replace(g, post_indices=g.post_indices.roll(1)))
    else:
        other = replace(c, conductance=replace(c.conductance, inhibitory_decay_ms=20.))
    with pytest.raises(ValueError, match="configuration"):
        HeterogeneousCircuitState.from_sections(sections, other)
    with pytest.raises(ValueError, match="configuration"):
        simulate_heterogeneous_circuit(other, impulse()[1:], initial_state=state)


def test_corrupt_queue_or_step_is_rejected_and_export_isolated():
    c = config()
    state = simulate_heterogeneous_circuit(c, impulse()[:1]).final_state
    sections = state.to_sections(c)
    sections[SECTION]["pending_inhibitory_nS"].fill_(-1)
    assert state.pending_inhibitory_nS.min() >= 0
    with pytest.raises(ValueError, match="non-negative"):
        HeterogeneousCircuitState.from_sections(sections, c)
    sections = state.to_sections(c)
    sections[SECTION]["logical_step"] = 2
    with pytest.raises(ValueError, match="logical_step"):
        HeterogeneousCircuitState.from_sections(sections, c)
    with pytest.raises(ValueError, match="enclosing"):
        HeterogeneousCircuitState.from_sections(state.to_sections(c), c, expected_logical_step=2)


@pytest.mark.parametrize("delays", [(0, 3, 2), (1.5, 3, 2), (True, 3, 2), (1, 3)])
def test_rejects_invalid_delays(delays):
    with pytest.raises(ValueError, match="positive integer delay"):
        replace(config(), delay_steps=delays)


def test_bounds_pending_memory_before_allocation():
    c = replace(config(), delay_steps=(10**8, 3, 2))
    with pytest.raises(ValueError, match="buffer exceeds"):
        simulate_heterogeneous_circuit(c, impulse())


def test_float32_ring_wrap_and_overlapping_arrivals_against_scalar_reference():
    import math
    c = config()
    c = replace(c, connectivity=replace(c.connectivity, weights_nS=c.connectivity.weights_nS.float()))
    current = torch.zeros(12, 1, 3)
    current[:6, 0, :2] = 1e6
    trace = simulate_heterogeneous_circuit(c, current)
    g_exc = [0.] * 3
    g_inh = [0.] * 3
    v = [p.resting_potential_mV for p in c.neurons.parameters]
    for t in range(len(current)):
        for j in range(3):
            g_exc[j] *= math.exp(-c.dt_ms / c.conductance.excitatory_decay_ms)
            g_inh[j] *= math.exp(-c.dt_ms / c.conductance.inhibitory_decay_ms)
        for pre, post, weight, inh, delay in zip(
            c.connectivity.pre_indices.tolist(), c.connectivity.post_indices.tolist(),
            c.connectivity.weights_nS.tolist(), c.connectivity.is_inhibitory.tolist(), c.delay_steps,
        ):
            if t >= delay and trace.spikes[t - delay, 0, pre]:
                (g_inh if inh else g_exc)[post] += weight
        assert trace.excitatory_current_pA[t, 0].tolist() == pytest.approx(
            [g * (c.conductance.excitatory_reversal_mV - x) for g, x in zip(g_exc, v)], abs=1e-4
        )
        assert trace.inhibitory_current_pA[t, 0].tolist() == pytest.approx(
            [g * (c.conductance.inhibitory_reversal_mV - x) for g, x in zip(g_inh, v)], abs=1e-4
        )
        v = trace.voltage_mV[t, 0].tolist()
