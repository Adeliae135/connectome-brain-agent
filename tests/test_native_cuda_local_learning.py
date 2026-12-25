"""Native local learning: actual CUDA parity, transaction and overflow gates."""
from dataclasses import fields,replace
import os
import pytest
import torch

from core.prepared_heterogeneous_circuit import PreparedLearningCircuit
from core.heterogeneous_adex_circuit import HeterogeneousCircuitState
from evaluation.heterogeneous_circuit_benchmark import _assert_sections
from evaluation.heterogeneous_learning_benchmark import learning_workload,condition
from evaluation.native_cuda_local_learning import CUDA_SOURCE,NativeCudaLearningCircuit,NativeCudaLocalPlasticity


def test_native_local_source_contract():
    assert "oldslot=(s.slot+s.d-d)%s.d" in CUDA_SOURCE
    assert "i<0||i>=s.n||k<0||k>=s.n||d<1||d>s.d" in CUDA_SOURCE
    assert "delta_ok[j]=isfinite(delta)" in CUDA_SOURCE
    assert "change_ok[j]=isfinite(change)" in CUDA_SOURCE
    assert "if(mode==0)check_local_tensor(eligibility,{0}" in CUDA_SOURCE
    cfg,_,reward,budget=learning_workload(8,4,torch.device("cpu"))
    cfg,_=condition(cfg,reward,budget,"competitive")
    with pytest.raises(ValueError,match="actual FP32 CUDA"):
        NativeCudaLearningCircuit(cfg)


@pytest.fixture
def cuda():
    if os.environ.get("CONNECTOME_NATIVE_COMPILE_TESTS")!="1" or os.environ.get("CONNECTOME_NATIVE_TEST_DEVICE")!="cuda":
        pytest.skip("dedicated actual CUDA job required")
    if not torch.cuda.is_available():
        pytest.skip("actual CUDA unavailable")
    return torch.device("cuda")


def compare_state(a,b):
    for f in fields(a):
        x,y=getattr(a,f.name),getattr(b,f.name)
        assert torch.equal(x,y),f.name
        if x.is_floating_point():
            assert torch.equal(torch.signbit(x),torch.signbit(y)),f.name


@pytest.mark.parametrize("mode,empty",[("pair",False),("reward",False),("pair",True),("reward",True)])
def test_native_local_exact_edge_updates(cuda,mode,empty):
    cfg,_,reward,budget=learning_workload(37,12,cuda)
    if empty:
        g=cfg.connectivity
        cfg=replace(cfg,connectivity=replace(g,pre_indices=g.pre_indices[:0],
            post_indices=g.post_indices[:0],weights_nS=g.weights_nS[:0],
            is_inhibitory=g.is_inhibitory[:0]),delay_steps=())
    cfg,_=condition(cfg,reward,budget,mode)
    circuit=NativeCudaLearningCircuit(cfg)
    learner=circuit._learner
    adapter=circuit._compiled_learning
    batch=2
    old=learner.initial_state(batch)
    ar=old.arrival_trace.clone();post=old.post_trace.clone();history=old.spike_history.clone()
    ar[:,::2]=0.125;ar[:,1::3]=-0.;post[:,::3]=0.25;post[:,1::3]=-0.
    history[::2,:,::3]=True
    w=old.weights_nS.clone()
    w[:,~learner.graph.is_inhibitory]=-0.
    old=replace(old,arrival_trace=ar,post_trace=post,spike_history=history,weights_nS=w)
    if mode=="reward":
        el=old.eligibility.clone()
        el[:,::2]=0.125
        el[:,1::3]=-0.
        el[:,learner.graph.is_inhibitory]=0.
        old=replace(old,eligibility=el)
    native=old
    for t in range(learner.max_delay,learner.max_delay+12):
        emitted=torch.arange(37,device=cuda).unsqueeze(0).expand(batch,-1)
        emitted=((emitted+t+torch.arange(batch,device=cuda)[:,None])%5==0)
        signal=(torch.tensor([0.,0.] if t%3==0 else [1.,-.5],device=cuda)
                if mode=="reward" else None)
        zero=mode=="reward" and t%3==0
        before=replace(native,**{f.name:getattr(native,f.name).clone() for f in fields(native)})
        a,p,delta,h=learner._local_step_unchecked(emitted,old,logical_step=t,dt_ms=cfg.dt_ms)
        if mode=="pair":
            old=learner._pair_update(old,a,p,delta,h)
        elif zero:
            old=learner._zero_reward_update(old,a,p,delta,h,dt_ms=cfg.dt_ms)
        else:
            old,finite,_=learner._reward_update(old,a,p,delta,h,dt_ms=cfg.dt_ms,modulator=signal)
            assert finite
        new,valid,fd,fc,fb=adapter.step(emitted,native,logical_step=t,modulator=signal,zero_reward=zero)
        assert bool(valid & fd & fc & fb)
        compare_state(before,native)
        compare_state(old,new)
        native=new
    assert adapter.native_step_calls==12


@pytest.mark.parametrize("mode",["pair","reward","competitive"])
def test_native_local_full_circuit_and_restore(cuda,mode):
    cfg,drive,reward,budget=learning_workload(64,16,cuda)
    cfg,signal=condition(cfg,reward,budget,mode)
    ref=PreparedLearningCircuit(cfg)
    native=NativeCudaLearningCircuit(cfg)
    a=ref.simulate(drive,modulator=signal)
    b=native.simulate(drive,modulator=signal)
    assert torch.equal(a.spikes,b.spikes)
    for k in ("voltage_mV","adaptation_pA","excitatory_current_pA","inhibitory_current_pA"):
        torch.testing.assert_close(getattr(a,k),getattr(b,k),rtol=1e-4,atol=2e-3)
    _assert_sections(a.final_state.to_sections(cfg),b.final_state.to_sections(cfg),rtol=1e-4,atol=2e-3)
    first=native.simulate(drive[:7],modulator=None if signal is None else signal[:7])
    saved=HeterogeneousCircuitState.from_sections(first.final_state.to_sections(cfg),cfg,expected_logical_step=7)
    last=native.simulate(drive[7:],initial_state=saved,modulator=None if signal is None else signal[7:])
    _assert_sections(b.final_state.to_sections(cfg),last.final_state.to_sections(cfg),rtol=1e-4,atol=2e-3)
    assert torch.equal(torch.cat((first.spikes,last.spikes)),b.spikes)
    assert native._compiled_learning.native_step_calls==32
    delay=native._compiled_learning.delay
    before=delay[0].clone()
    delay[0]=-1
    try:
        with pytest.raises(ValueError,match="delay map changed"):
            native.simulate(drive[:1],modulator=None if signal is None else signal[:1])
    finally:
        delay[0]=before


def test_native_local_overflow_before_clipping(cuda):
    cfg,drive,reward,budget=learning_workload(32,8,cuda)
    cfg,signal=condition(cfg,reward,budget,"reward")
    c=NativeCudaLearningCircuit(cfg)
    l=c._learner
    s=l.initial_state(1)
    e=torch.where(l.graph.is_inhibitory,0.,torch.full_like(s.eligibility,1e30))
    s=replace(s,eligibility=e)
    before=replace(s,**{f.name:getattr(s,f.name).clone() for f in fields(s)})
    _,_,fd,fc,fb=c._compiled_learning.step(torch.zeros((1,32),device=cuda,dtype=torch.bool),s,
        logical_step=0,modulator=torch.tensor([1e30],device=cuda),zero_reward=False)
    assert bool(fd & fb) and not bool(fc)
    compare_state(before,s)
    first=c.simulate(drive[:1],modulator=torch.zeros((1,1),device=cuda)).final_state
    bad=replace(first,plasticity=replace(first.plasticity,eligibility=e.clone()))
    checkpoint=bad.to_sections(cfg)
    with pytest.raises(ValueError,match="chunk rejected"):
        c.simulate(drive[1:2],initial_state=bad,modulator=torch.full((1,1),1e30,device=cuda))
    _assert_sections(checkpoint,bad.to_sections(cfg),rtol=0,atol=0)
