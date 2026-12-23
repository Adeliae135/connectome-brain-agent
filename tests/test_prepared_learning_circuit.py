from dataclasses import replace

import pytest
import torch

from core.heterogeneous_adex_circuit import simulate_heterogeneous_circuit
from core.prepared_heterogeneous_circuit import PreparedFixedCircuit, PreparedLearningCircuit
from evaluation.heterogeneous_circuit_benchmark import _assert_sections
from evaluation.heterogeneous_learning_benchmark import condition, learning_workload
from test_delayed_pair_stdp import config, stimulus
from test_delayed_three_factor_stdp import reward_config


@pytest.mark.parametrize("mode", ["pair","reward","competitive"])
@pytest.mark.parametrize("split", [1,5,8])
def test_prepared_learning_matches_reference_and_resume(mode,split):
    base,drive,reward,budget=learning_workload(32,16,torch.device("cpu"))
    cfg,signal=condition(base,reward,budget,mode)
    prepared=PreparedLearningCircuit(cfg)
    ref=simulate_heterogeneous_circuit(cfg,drive,modulator=signal)
    out=prepared.simulate(drive,modulator=signal)
    first=prepared.simulate(drive[:split],modulator=None if signal is None else signal[:split])
    second=prepared.simulate(drive[split:],initial_state=first.final_state,
                             modulator=None if signal is None else signal[split:])
    for name in ("voltage_mV","adaptation_pA","excitatory_current_pA","inhibitory_current_pA","spikes"):
        torch.testing.assert_close(getattr(out,name),getattr(ref,name))
        torch.testing.assert_close(torch.cat([getattr(first,name),getattr(second,name)]),getattr(out,name))
    _assert_sections(out.final_state.to_sections(cfg),ref.final_state.to_sections(cfg))
    _assert_sections(second.final_state.to_sections(cfg),ref.final_state.to_sections(cfg))


def test_prepare_snapshots_graph_and_preserves_original_state():
    c=reward_config()
    p=PreparedLearningCircuit(c)
    current=stimulus()
    r=torch.zeros(12,2,dtype=torch.float64)
    r[5,0]=1.
    first=p.simulate(current[:4],modulator=r[:4])
    saved=first.final_state.to_sections(c)
    expected=p.simulate(current[4:],initial_state=first.final_state,modulator=r[4:])
    c.connectivity.weights_nS.fill_(.9)
    actual=p.simulate(current[4:],initial_state=first.final_state,modulator=r[4:])
    assert torch.equal(expected.spikes,actual.spikes)
    assert torch.equal(expected.final_state.plasticity.weights_nS,actual.final_state.plasticity.weights_nS)
    # The original input checkpoint remains unchanged.
    _assert_sections(first.final_state.to_sections(p._config),saved)


@pytest.mark.parametrize("mode", ["fixed","pair","reward"])
def test_mode_contract(mode):
    if mode=="fixed":
        with pytest.raises(ValueError,match="requires plasticity"):
            PreparedLearningCircuit(config(plastic=False))
        return
    c=config() if mode=="pair" else reward_config()
    p=PreparedLearningCircuit(c)
    with pytest.raises(ValueError,match="modulator"):
        p.simulate(stimulus(),modulator=torch.zeros(12,2) if mode=="pair" else None)
    with pytest.raises(ValueError,match="fixed weights"):
        PreparedFixedCircuit(c)


def test_nonfinite_intermediate_cannot_be_hidden_by_later_clipping(monkeypatch):
    c=config()
    p=PreparedLearningCircuit(c)
    first=p.simulate(stimulus()[:1])
    before=first.final_state.to_sections(c)
    kernel=p._learner._local_step_unchecked
    def bad(*args,**kwargs):
        a,b,delta,h=kernel(*args,**kwargs)
        if kwargs["logical_step"]==2:
            delta=delta.clone()
            delta[0,0]=float("inf")  # clamping alone would conceal this
        return a,b,delta,h
    monkeypatch.setattr(p._learner,"_local_step_unchecked",bad)
    with pytest.raises(ValueError,match="chunk rejected"):
        p.simulate(stimulus()[1:],initial_state=first.final_state)
    _assert_sections(first.final_state.to_sections(c),before)


def test_three_factor_overflow_rejected_without_mutating_input():
    c=reward_config()
    c=replace(c,plasticity_parameters=replace(c.plasticity_parameters,learning_rate=1e308))
    p=PreparedLearningCircuit(c)
    r=torch.zeros(12,2,dtype=torch.float64)
    first=p.simulate(stimulus()[:3],modulator=r[:3])
    saved=first.final_state.to_sections(c)
    # Finite reward and rate whose product overflows before clipping.
    r[3,0]=1e308
    with pytest.raises(ValueError,match="chunk rejected"):
        p.simulate(stimulus()[3:],modulator=r[3:],initial_state=first.final_state)
    with pytest.raises(ValueError,match="overflow"):
        simulate_heterogeneous_circuit(c,stimulus()[3:],modulator=r[3:],initial_state=first.final_state)
    _assert_sections(first.final_state.to_sections(c),saved)


@pytest.mark.parametrize("mode", ["pair","reward","competitive"])
def test_empty_graph_and_zero_reward_limits(mode):
    if mode=="pair":
        c=config(empty=True)
        signal=None
    else:
        c=reward_config(empty=True)
        if mode=="competitive":
            c=replace(c,excitatory_budget_nS=1.)
        signal=torch.zeros(12,2,dtype=torch.float64)
    ref=simulate_heterogeneous_circuit(c,stimulus(),modulator=signal)
    out=PreparedLearningCircuit(c).simulate(stimulus(),modulator=signal)
    assert torch.equal(out.spikes,ref.spikes)
    _assert_sections(out.final_state.to_sections(c),ref.final_state.to_sections(c))
