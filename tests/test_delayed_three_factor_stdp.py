from dataclasses import replace
import math

import pytest
import torch

from core.brain_state import BrainStateManager, BrainStateSnapshot
from core.delayed_three_factor_stdp import DelayedThreeFactorSTDP
from core.eligibility_traces import ThreeFactorSTDPParameters
from core.heterogeneous_adex_circuit import HeterogeneousCircuitState, SECTION, simulate_heterogeneous_circuit
from core.prepared_heterogeneous_circuit import PreparedFixedCircuit
from test_delayed_pair_stdp import config, stimulus


def reward_config(empty=False):
    return replace(config(plastic=False, empty=empty),
                   plasticity_parameters=ThreeFactorSTDPParameters(a_plus=.1, a_minus=.12,
                                                                   tau_eligibility_ms=10.))


def test_delayed_signed_reward_only_updates_eligible_edges():
    c = reward_config()
    l = c.learner()
    s = l.initial_state(3)
    spikes = torch.zeros(6, 3, 3, dtype=torch.bool)
    spikes[0, :2, :2] = True
    spikes[2, :2, 2] = True
    for t in range(5):
        s = l.step(spikes[t], s, logical_step=t, dt_ms=.2, modulator=torch.zeros(3, dtype=torch.float64))
    assert torch.equal(s.weights_nS, c.connectivity.weights_nS.expand(3, -1))
    assert s.eligibility[0].tolist() == pytest.approx(
        [.1 * math.exp(-.2/20) * math.exp(-.4/10),
         -.12 * math.exp(-.2/20) * math.exp(-.2/10), 0.])
    prev = s.eligibility.clone()
    s = l.step(spikes[5], s, logical_step=5, dt_ms=.2, modulator=torch.tensor([1., -1., 1.], dtype=torch.float64))
    expected = prev * math.exp(-.2/10)
    assert torch.allclose(s.eligibility, expected)
    assert torch.allclose(s.weights_nS, c.connectivity.weights_nS + expected * torch.tensor([[1.], [-1.], [1.]]))
    assert s.weights_nS[2].tolist() == [.5, .5, 2.]


def test_simultaneous_and_disconnected_edges_no_credit():
    c = reward_config()
    l = c.learner()
    s = l.initial_state(1)
    signal = torch.ones(1, dtype=torch.float64)
    s = l.step(torch.tensor([[True, False, False]]), s, logical_step=0, dt_ms=.2, modulator=signal)
    s = l.step(torch.tensor([[False, False, True]]), s, logical_step=1, dt_ms=.2, modulator=signal)
    assert s.eligibility[0,0] == 0 and s.weights_nS[0,0] == .5


def test_bounds_same_step_and_no_graph_mutation():
    c = reward_config()
    c = replace(c, plasticity_parameters=replace(c.plasticity_parameters, learning_rate=100.))
    trace = simulate_heterogeneous_circuit(c, stimulus()[:4], modulator=torch.ones(4,2,dtype=torch.float64))
    assert trace.final_state.plasticity.weights_nS[0].tolist() == [1.,0.,2.]
    assert c.connectivity.weights_nS.tolist() == [.5,.5,2.]


@pytest.mark.parametrize("split", [1, 3, 4, 6])
def test_disk_resume_with_delayed_reward(tmp_path, split):
    c = reward_config()
    current = stimulus()
    rewards = torch.zeros(12,2,dtype=torch.float64)
    rewards[5,0] = 1.
    rewards[7,0] = -.4
    full = simulate_heterogeneous_circuit(c, current, modulator=rewards)
    first = simulate_heterogeneous_circuit(c, current[:split], modulator=rewards[:split])
    mgr = BrainStateManager(tmp_path / "three_factor")
    mgr.save(BrainStateSnapshot(sections=first.final_state.to_sections(c), logical_step=split, model_version="test"))
    restored = HeterogeneousCircuitState.from_sections(mgr.load().sections, c, expected_logical_step=split)
    prior = restored.plasticity.eligibility.clone()
    second = simulate_heterogeneous_circuit(c, current[split:], modulator=rewards[split:], initial_state=restored)
    for name in ("voltage_mV", "adaptation_pA", "spikes", "excitatory_current_pA", "inhibitory_current_pA"):
        assert torch.equal(torch.cat([getattr(first,name), getattr(second,name)]), getattr(full,name))
    for name in ("arrival_trace","post_trace","eligibility","weights_nS","spike_history"):
        assert torch.equal(getattr(second.final_state.plasticity,name), getattr(full.final_state.plasticity,name))
    assert torch.equal(restored.plasticity.eligibility, prior)


def test_zero_modulation_matches_fixed_and_empty():
    c = reward_config()
    current = stimulus()
    rewards = torch.zeros(12,2,dtype=torch.float64)
    fixed = simulate_heterogeneous_circuit(config(plastic=False), current)
    reward = simulate_heterogeneous_circuit(c, current, modulator=rewards)
    for name in ("voltage_mV","adaptation_pA","spikes","excitatory_current_pA","inhibitory_current_pA"):
        assert torch.equal(getattr(fixed,name),getattr(reward,name))
    assert reward.final_state.plasticity.eligibility.abs().sum() > 0
    assert torch.equal(reward.final_state.plasticity.weights_nS,c.connectivity.weights_nS.expand(2,-1))
    empty = simulate_heterogeneous_circuit(reward_config(empty=True), current, modulator=rewards)
    assert empty.final_state.plasticity.eligibility.shape == (2,0)


@pytest.mark.parametrize("bad", [None, torch.zeros(12), torch.zeros(12,2),
                                torch.full((12,2), float("nan"), dtype=torch.float64)])
def test_modulation_contract(bad):
    with pytest.raises(ValueError, match="modulator"):
        simulate_heterogeneous_circuit(reward_config(), stimulus(), modulator=bad)


def test_modulation_not_accepted_on_other_modes():
    rewards = torch.zeros(12,2,dtype=torch.float64)
    for c in (config(),config(plastic=False)):
        with pytest.raises(ValueError, match="modulator"):
            simulate_heterogeneous_circuit(c, stimulus(), modulator=rewards)
    with pytest.raises(ValueError, match="fixed weights"):
        PreparedFixedCircuit(reward_config())


@pytest.mark.parametrize("bad", ["missing","shape","dtype","nan","inhibitory","wrong_rule"])
def test_eligibility_checkpoint_rejections(bad):
    c = reward_config()
    s = simulate_heterogeneous_circuit(c, stimulus()[:3], modulator=torch.zeros(3,2,dtype=torch.float64)).final_state
    sections = s.to_sections(c)
    state = sections[SECTION]["plasticity"]
    if bad == "missing":
        del state["eligibility"]
    elif bad == "shape":
        state["eligibility"] = state["eligibility"][:,:1]
    elif bad == "dtype":
        state["eligibility"] = state["eligibility"].float()
    elif bad == "nan":
        state["eligibility"][0,0] = float("nan")
    elif bad == "inhibitory":
        state["eligibility"][0,2] = 1.
    else:
        c = config()
    with pytest.raises(ValueError):
        HeterogeneousCircuitState.from_sections(sections,c)


def test_pair_checkpoint_rejects_injected_eligibility():
    c = config()
    s = simulate_heterogeneous_circuit(c, stimulus()[:3]).final_state
    sections = s.to_sections(c)
    state = sections[SECTION]["plasticity"]
    state["eligibility"] = torch.zeros_like(state["weights_nS"])
    with pytest.raises(ValueError, match="rule mismatch"):
        HeterogeneousCircuitState.from_sections(sections,c)


def test_reward_preserves_inflight_events_and_changes_later_emissions():
    c = reward_config()
    current = stimulus()
    rewards = torch.zeros(12,2,dtype=torch.float64)
    rewards[2,0] = 1.
    trace = simulate_heterogeneous_circuit(c,current,modulator=rewards)
    assert trace.spikes[0,0,:2].all() and trace.spikes[2,0,2]
    # At t=3 the slow t=0 event retains its original weight.
    g = .5 * math.exp(-c.dt_ms / 5.)**2 + .5
    assert trace.excitatory_current_pA[3,0,2] == pytest.approx(g * -trace.voltage_mV[2,0,2].item())
    after = simulate_heterogeneous_circuit(c,current[:4],modulator=rewards[:4]).final_state
    assert after.plasticity.weights_nS[0].tolist() == pytest.approx([.5+.1*math.exp(-.2/20),.5,2.])
    # The new t=4 emission uses the learned fast-edge weight.
    g = g * math.exp(-2*c.dt_ms/5.) + after.plasticity.weights_nS[0,0].item()
    assert trace.excitatory_current_pA[5,0,2] == pytest.approx(g * -trace.voltage_mV[4,0,2].item())
