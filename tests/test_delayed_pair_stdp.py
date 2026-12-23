from dataclasses import replace
import math

import pytest
import torch

from core.adaptive_dynamics import AdExParameters
from core.brain_state import BrainStateManager, BrainStateSnapshot
from core.delayed_pair_stdp import DelayedPairSTDP
from core.heterogeneous_adex import HeterogeneousAdExConfiguration
from core.heterogeneous_adex_circuit import (
    HeterogeneousCircuitConfiguration, HeterogeneousCircuitState, SECTION,
    simulate_heterogeneous_circuit,
)
from core.sparse_connectivity import SparseConnectivity
from core.synaptic_plasticity import PairSTDPParameters


def config(plastic=True, empty=False):
    neurons = HeterogeneousAdExConfiguration(
        ("exc", "inh", "post"),
        (AdExParameters(), AdExParameters(capacitance_pF=100.), AdExParameters()),
    )
    graph = SparseConnectivity(
        torch.tensor([] if empty else [0, 0, 1], dtype=torch.int64),
        torch.tensor([] if empty else [2, 2, 2], dtype=torch.int64),
        torch.tensor([] if empty else [.5, .5, 2.], dtype=torch.float64),
        torch.tensor([] if empty else [False, False, True], dtype=torch.bool), 3, 3,
    )
    p = PairSTDPParameters(a_plus=.1, a_minus=.12, weight_max=1.)
    return HeterogeneousCircuitConfiguration(neurons, graph, () if empty else (1, 3, 2), .2,
                                             plasticity_parameters=p if plastic else None)


def test_arrival_order_specific_potentiation_and_depression():
    c = config()
    learner = DelayedPairSTDP(c.connectivity, c.delay_steps, c.plasticity_parameters)
    state = learner.initial_state(2)
    # An emitted spike at t=0, a post spike at t=2. Fast edge arrives t=1
    # and potentiates; slow edge arrives t=3 and depresses.
    sequence = torch.zeros(4, 2, 3, dtype=torch.bool)
    sequence[0, 0, :2] = True
    sequence[2, 0, 2] = True
    for t, event in enumerate(sequence):
        state = learner.step(event, state, logical_step=t, dt_ms=c.dt_ms)
    expected = [.5 + .1 * math.exp(-.2/20), .5 - .12 * math.exp(-.2/20), 2.]
    assert state.weights_nS[0].tolist() == pytest.approx(expected)
    assert state.weights_nS[1].tolist() == [.5, .5, 2.]
    learner.validate(state, 2, 4)


def test_simultaneous_arrival_and_post_does_not_pair():
    c = config()
    learner = DelayedPairSTDP(c.connectivity, c.delay_steps, c.plasticity_parameters)
    state = learner.initial_state(1)
    state = learner.step(torch.tensor([[True, False, False]]), state, logical_step=0, dt_ms=.2)
    state = learner.step(torch.tensor([[False, False, True]]), state, logical_step=1, dt_ms=.2)
    assert state.weights_nS[0, 0] == .5


def test_bounded_learning_and_fixed_inhibitory_weights():
    c = config()
    p = replace(c.plasticity_parameters, a_plus=10., a_minus=10.)
    learner = DelayedPairSTDP(c.connectivity, c.delay_steps, p)
    state = learner.initial_state(1)
    for t in range(8):
        state = learner.step(torch.tensor([[t == 0, t == 0, t == 2]]), state,
                             logical_step=t, dt_ms=.2)
    assert state.weights_nS.tolist() == [[1., 0., 2.]]


def stimulus():
    current = torch.zeros(12, 2, 3, dtype=torch.float64)
    current[0, 0, :2] = 1e6
    current[2, 0, 2] = 1e6
    current[4, 0, :2] = 1e6
    return current


def test_inflight_weight_uses_emission_time_and_future_event_uses_learned_weight():
    c = config()
    trace = simulate_heterogeneous_circuit(c, stimulus())
    assert trace.spikes[0, 0, :2].all() and trace.spikes[2, 0, 2]
    # Slow edge from t0 still contributes its original .5 nS at t3.
    g = .5 * math.exp(-c.dt_ms / 5.)**2 + .5
    assert trace.excitatory_current_pA[3, 0, 2] == pytest.approx(
        g * -trace.voltage_mV[2, 0, 2].item())
    # Before next emission t4, the two excitatory weights already diverged.
    after = simulate_heterogeneous_circuit(c, stimulus()[:4]).final_state
    assert after.plasticity.weights_nS[0].tolist() == pytest.approx(
        [.5 + .1 * math.exp(-.2/20), .5 - .12 * math.exp(-.2/20), 2.])
    # The fast emission at t4 uses the previously potentiated weight.
    g = g * math.exp(-2*c.dt_ms/5.) + after.plasticity.weights_nS[0, 0].item()
    assert trace.excitatory_current_pA[5, 0, 2] == pytest.approx(g * -trace.voltage_mV[4, 0, 2].item())
    assert torch.equal(c.connectivity.weights_nS, torch.tensor([.5, .5, 2.], dtype=torch.float64))


@pytest.mark.parametrize("split", [1, 2, 3, 5])
def test_disk_roundtrip_preserves_traces_learned_weights_history_and_events(tmp_path, split):
    c = config()
    current = stimulus()
    full = simulate_heterogeneous_circuit(c, current)
    first = simulate_heterogeneous_circuit(c, current[:split])
    mgr = BrainStateManager(tmp_path / "stdp")
    mgr.save(BrainStateSnapshot(sections=first.final_state.to_sections(c),
                                logical_step=split, model_version="delayed-pair-stdp"))
    snap = mgr.load()
    recovered = HeterogeneousCircuitState.from_sections(snap.sections, c, expected_logical_step=split)
    before = recovered.plasticity.spike_history.clone()
    second = simulate_heterogeneous_circuit(c, current[split:], initial_state=recovered)
    for field in ("voltage_mV", "adaptation_pA", "spikes", "excitatory_current_pA", "inhibitory_current_pA"):
        assert torch.equal(torch.cat((getattr(first, field), getattr(second, field))), getattr(full, field))
    for field in ("arrival_trace", "post_trace", "weights_nS", "spike_history"):
        assert torch.equal(getattr(second.final_state.plasticity, field), getattr(full.final_state.plasticity, field))
    assert torch.equal(recovered.plasticity.spike_history, before)


def test_zero_learning_matches_fixed_circuit_and_empty_graph():
    fixed = config(plastic=False)
    c = replace(fixed, plasticity_parameters=PairSTDPParameters(a_plus=0., a_minus=0., weight_max=1.))
    a = simulate_heterogeneous_circuit(fixed, stimulus())
    b = simulate_heterogeneous_circuit(c, stimulus())
    for field in ("voltage_mV", "adaptation_pA", "spikes", "excitatory_current_pA", "inhibitory_current_pA"):
        assert torch.equal(getattr(a, field), getattr(b, field))
    assert torch.equal(b.final_state.plasticity.weights_nS, fixed.connectivity.weights_nS.expand(2, -1))
    empty = simulate_heterogeneous_circuit(config(empty=True), stimulus())
    assert empty.final_state.plasticity.weights_nS.shape == (2, 0)


@pytest.mark.parametrize("change", ["inhibitory", "bounds", "history", "trace", "missing", "dtype"])
def test_corrupt_learning_checkpoint_rejected(change):
    c = config()
    state = simulate_heterogeneous_circuit(c, stimulus()[:1]).final_state
    sections = state.to_sections(c)
    p = sections[SECTION]["plasticity"]
    if change == "inhibitory":
        p["weights_nS"][:, 2] = 1.
    elif change == "bounds":
        p["weights_nS"][:, 0] = 2.
    elif change == "history":
        p["spike_history"][2].fill_(True)
    elif change == "trace":
        p["arrival_trace"].fill_(float("nan"))
    elif change == "missing":
        del sections[SECTION]["plasticity"]
    else:
        p["spike_history"] = p["spike_history"].float()
    with pytest.raises(ValueError):
        HeterogeneousCircuitState.from_sections(sections, c)


def test_configuration_and_weight_policy_guard():
    c = config()
    state = simulate_heterogeneous_circuit(c, stimulus()[:1]).final_state
    for other in (replace(c, plasticity_parameters=None),
                  replace(c, plasticity_parameters=replace(c.plasticity_parameters, a_plus=.2))):
        with pytest.raises(ValueError, match="configuration"):
            HeterogeneousCircuitState.from_sections(state.to_sections(c), other)
    with pytest.raises(ValueError, match="bounds"):
        replace(c, plasticity_parameters=replace(c.plasticity_parameters, weight_max=.1))
    with pytest.raises(ValueError, match="non-negative"):
        replace(c, plasticity_parameters=replace(c.plasticity_parameters, weight_min=-1.))
