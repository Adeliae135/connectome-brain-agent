from dataclasses import replace

import pytest
import torch

from core.brain_state import BrainStateManager, BrainStateSnapshot
from core.heterogeneous_adex_circuit import HeterogeneousCircuitState, SECTION, simulate_heterogeneous_circuit
from core.sparse_connectivity import SparseConnectivity
from core.delayed_three_factor_stdp import DelayedThreeFactorSTDP
from test_delayed_pair_stdp import config, stimulus
from test_delayed_three_factor_stdp import reward_config


def competitive():
    c = reward_config()
    return replace(c, excitatory_budget_nS=1.1)


def test_local_competition_scales_only_over_budget_excitatory_target_and_batch():
    c = competitive()
    # Two separate targets, each with an excitatory pair and one inhibitory edge.
    g = SparseConnectivity(torch.tensor([0,1,2,0,1,2]), torch.tensor([1,1,1,2,2,2]),
                           torch.tensor([.5,.5,2.,.5,.5,2.],dtype=torch.float64),
                           torch.tensor([False,False,True,False,False,True]),3,3)
    learner = DelayedThreeFactorSTDP(g,(1,)*6,c.plasticity_parameters,excitatory_budget_nS=1.1)
    s = learner.initial_state(2)
    e = torch.tensor([[.5,.3,0.,.01,-.1,0.], [.5,.3,0.,.01,-.1,0.]],dtype=torch.float64)
    s = replace(s, eligibility=e)
    result = learner.step(torch.zeros(2,3,dtype=torch.bool),s,logical_step=0,dt_ms=.2,
                          modulator=torch.tensor([1.,0.],dtype=torch.float64))
    updated = (s.weights_nS + result.eligibility).clamp(0.,1.)
    factor = 1.1 / updated[0,:2].sum()
    assert torch.allclose(result.weights_nS[0,:2],updated[0,:2]*factor)
    assert torch.allclose(result.weights_nS[0,3:5],updated[0,3:5])
    assert result.weights_nS[:,[2,5]].tolist() == [[2.,2.],[2.,2.]]
    assert torch.equal(result.weights_nS[1],s.weights_nS[1])
    assert torch.equal(s.weights_nS,g.weights_nS.expand(2,-1))


@pytest.mark.parametrize("bad",[0.,-1.,float("nan"),float("inf"),True,.9])
def test_invalid_or_initially_exceeded_budget(bad):
    with pytest.raises(ValueError,match="budget"):
        replace(reward_config(),excitatory_budget_nS=bad)


def test_requires_reward_mode_and_zero_floor():
    for c in (config(),config(plastic=False)):
        with pytest.raises(ValueError,match="three-factor"):
            replace(c,excitatory_budget_nS=1.1)
    c = competitive()
    with pytest.raises(ValueError,match="zero lower"):
        replace(c,plasticity_parameters=replace(c.plasticity_parameters,weight_min=.1))


@pytest.mark.parametrize("split",[2,4,6])
def test_continuation_and_budget_checkpoint_binding(tmp_path,split):
    c = competitive()
    c = replace(c,plasticity_parameters=replace(c.plasticity_parameters,a_plus=10.,a_minus=.1))
    current=stimulus()
    signal=torch.zeros(12,2,dtype=torch.float64)
    signal[2,0]=1.
    signal[6,0]=1.
    full=simulate_heterogeneous_circuit(c,current,modulator=signal)
    first=simulate_heterogeneous_circuit(c,current[:split],modulator=signal[:split])
    mgr=BrainStateManager(tmp_path/"budget")
    mgr.save(BrainStateSnapshot(sections=first.final_state.to_sections(c),logical_step=split,model_version="budget"))
    restored=HeterogeneousCircuitState.from_sections(mgr.load().sections,c,expected_logical_step=split)
    second=simulate_heterogeneous_circuit(c,current[split:],modulator=signal[split:],initial_state=restored)
    assert torch.equal(torch.cat([first.spikes,second.spikes]),full.spikes)
    for field in ("voltage_mV","adaptation_pA","excitatory_current_pA","inhibitory_current_pA"):
        assert torch.equal(torch.cat([getattr(first,field),getattr(second,field)]),getattr(full,field))
    for field in ("weights_nS","eligibility","spike_history","arrival_trace","post_trace"):
        assert torch.equal(getattr(second.final_state.plasticity,field),getattr(full.final_state.plasticity,field))
    assert full.final_state.plasticity.weights_nS[0,:2].sum() <= 1.1+1e-12
    for budget in (None,1.2):
        with pytest.raises(ValueError,match="configuration"):
            HeterogeneousCircuitState.from_sections(first.final_state.to_sections(c),replace(c,excitatory_budget_nS=budget))


def test_checkpoint_rejects_over_budget_but_individually_valid_weights():
    c=competitive()
    final=simulate_heterogeneous_circuit(c,stimulus()[:1],modulator=torch.zeros(1,2,dtype=torch.float64)).final_state
    sections=final.to_sections(c)
    sections[SECTION]["plasticity"]["weights_nS"][0,:2]=.8
    with pytest.raises(ValueError,match="budget"):
        HeterogeneousCircuitState.from_sections(sections,c)


def test_zero_reward_and_empty_graph():
    c=competitive()
    zero=torch.zeros(12,2,dtype=torch.float64)
    a=simulate_heterogeneous_circuit(c,stimulus(),modulator=zero)
    b=simulate_heterogeneous_circuit(reward_config(),stimulus(),modulator=zero)
    assert torch.equal(a.voltage_mV,b.voltage_mV)
    assert torch.equal(a.final_state.plasticity.weights_nS,b.final_state.plasticity.weights_nS)
    empty=replace(reward_config(empty=True),excitatory_budget_nS=1.)
    assert simulate_heterogeneous_circuit(empty,stimulus(),modulator=zero).final_state.plasticity.weights_nS.shape == (2,0)
