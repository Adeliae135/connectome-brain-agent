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


@pytest.mark.parametrize("budget",[None,1.1])
def test_zero_reward_skip_matches_dense_and_updates_eligibility(budget,monkeypatch):
    c=replace(reward_config(),excitatory_budget_nS=budget)
    skip=PreparedLearningCircuit(c)
    dense=PreparedLearningCircuit(c,skip_zero_reward=False)
    current=stimulus()
    reward=torch.zeros(12,2,dtype=torch.float64)
    reward[5,0]=1.
    reward[7,1]=-1.
    calls=[]
    original=skip._learner._reward_update
    def track(*args,**kwargs):
        calls.append(kwargs["modulator"].clone())
        return original(*args,**kwargs)
    monkeypatch.setattr(skip._learner,"_reward_update",track)
    observed=skip.simulate(current,modulator=reward)
    expected=dense.simulate(current,modulator=reward)
    assert len(calls)==2
    assert torch.equal(calls[0],reward[5]) and torch.equal(calls[1],reward[7])
    for field in ("voltage_mV","adaptation_pA","spikes","excitatory_current_pA","inhibitory_current_pA"):
        assert torch.equal(getattr(observed,field),getattr(expected,field))
    _assert_sections(observed.final_state.to_sections(c),expected.final_state.to_sections(c))
    zero=skip.simulate(current,modulator=torch.zeros_like(reward))
    assert len(calls)==2
    assert zero.final_state.plasticity.eligibility.abs().sum()>0
    assert torch.equal(zero.final_state.plasticity.weights_nS,c.connectivity.weights_nS.expand(2,-1))


def test_skip_preserves_invalid_zero_reward_intermediate_rejection(monkeypatch):
    c=reward_config()
    p=PreparedLearningCircuit(c)
    r=torch.zeros(12,2,dtype=torch.float64)
    original=p._learner._eligibility_update
    calls=0
    def invalid_once(state,delta,dt_ms):
        nonlocal calls
        calls+=1
        if calls==2:
            return torch.full_like(state.eligibility,float("inf"))
        if calls==3:
            return torch.zeros_like(state.eligibility) # conceal previous failure
        return original(state,delta,dt_ms)
    monkeypatch.setattr(p._learner,"_eligibility_update",invalid_once)
    with pytest.raises(ValueError,match="chunk rejected"):
        p.simulate(stimulus(),modulator=r)


def test_unrepresentable_learning_rate_is_not_silently_bypassed():
    base,drive,rewards,budget=learning_workload(32,16,torch.device("cpu"))
    cfg,_=condition(base,rewards,budget,"reward")
    cfg=replace(cfg,plasticity_parameters=replace(cfg.plasticity_parameters,learning_rate=1e100))
    zero=torch.zeros_like(rewards)
    with pytest.raises((RuntimeError,ValueError)):
        PreparedLearningCircuit(cfg).simulate(drive,modulator=zero)
    with pytest.raises((RuntimeError,ValueError)):
        simulate_heterogeneous_circuit(cfg,drive,modulator=zero)


@pytest.mark.parametrize("mode", ["fixed", "pair", "reward", "competitive"])
def test_bound_fingerprint_matches_rehash_and_rejects_corrupt_checkpoints(mode, monkeypatch):
    from core.heterogeneous_adex import HeterogeneousAdExConfiguration
    from core.heterogeneous_adex_circuit import HeterogeneousCircuitConfiguration
    base, drive, rewards, budget = learning_workload(32,16,torch.device("cpu"))
    cfg, signal = condition(base,rewards,budget,mode)
    factory = PreparedFixedCircuit if mode == "fixed" else PreparedLearningCircuit
    bound, rehash = factory(cfg), factory(cfg,recheck_configuration=True)

    def simulate(runtime, x, r, state=None):
        kwargs = {} if mode == "fixed" else {"modulator": r}
        return runtime.simulate(x,initial_state=state,**kwargs)

    ref = simulate(rehash,drive,signal)
    expected = ref.final_state.to_sections(cfg)
    calls = {"circuit": 0, "neuron": 0}

    def counted(cls, key):
        original = cls.fingerprint
        def wrapper(self,*args,**kwargs):
            calls[key]+=1
            return original(self,*args,**kwargs)
        monkeypatch.setattr(cls,"fingerprint",wrapper)
    counted(HeterogeneousCircuitConfiguration,"circuit")
    counted(HeterogeneousAdExConfiguration,"neuron")
    a = simulate(bound,drive[:7],None if signal is None else signal[:7])
    b = simulate(bound,drive[7:],None if signal is None else signal[7:],a.final_state)
    assert calls == {"circuit":0,"neuron":0}
    _assert_sections(b.final_state.to_sections(cfg),expected)
    for field in ("voltage_mV","adaptation_pA","excitatory_current_pA","inhibitory_current_pA","spikes"):
        assert torch.equal(torch.cat((getattr(a,field),getattr(b,field))),getattr(ref,field))
    state = a.final_state
    before = state.to_sections(cfg)
    for corrupt in (replace(state,config_fingerprint="0"*64),
                    replace(state,neuron=replace(state.neuron, config_fingerprint="0"*64)),
                    replace(state,neuron=replace(state.neuron,logical_step=-1)),
                    replace(state,pending_excitatory_nS=torch.full_like(state.pending_excitatory_nS,float("nan")))):
        with pytest.raises(ValueError):
            simulate(bound,drive[7:],None if signal is None else signal[7:],corrupt)
    if mode!="fixed":
        corrupt=replace(state,plasticity=replace(state.plasticity,weights_nS=torch.full_like(state.plasticity.weights_nS,2.)))
        with pytest.raises(ValueError):
            simulate(bound,drive[7:],None if signal is None else signal[7:],corrupt)
    _assert_sections(state.to_sections(cfg),before)


def test_prepared_private_tensor_guard_detects_data_writes():
    c=reward_config()
    p=PreparedLearningCircuit(c)
    r=torch.zeros(12,2,dtype=torch.float64)
    first=p.simulate(stimulus()[:3],modulator=r[:3])
    saved=first.final_state.to_sections(c)
    p._config.connectivity.weights_nS.data.add_(0.1)
    with pytest.raises(ValueError,match="static graph changed"):
        p.simulate(stimulus()[3:],initial_state=first.final_state,modulator=r[3:])
    _assert_sections(first.final_state.to_sections(c),saved)
