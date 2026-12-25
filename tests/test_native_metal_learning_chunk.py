"""Actual Metal gates; CPU validates only the source/availability contract."""
from dataclasses import replace
import os
import pytest
import torch
from core.adaptive_dynamics import AdExState,ConductanceState
from core.heterogeneous_adex_circuit import HeterogeneousCircuitState
from core.prepared_heterogeneous_circuit import PreparedLearningCircuit
from evaluation.heterogeneous_circuit_benchmark import _assert_sections
from evaluation.heterogeneous_learning_benchmark import learning_workload,condition
from evaluation.metal_incoming_benchmark import threshold_inputs
from evaluation.native_metal_learning_chunk import METAL_SOURCE,NativeMetalLearningCircuit


def test_metal_learning_contract():
    for name in ("integrate_step","emit_project","update_edge","finish_post_history","apply_budget"):
        assert METAL_SOURCE.count("kernel void "+name)==1
    assert "if(t>0)" in METAL_SOURCE
    assert "history[((start+t-1)%d)*n+i]=previous;" in METAL_SOURCE
    assert "int slot=(start+t+d-dl)%d;" in METAL_SOURCE
    assert "if(sp[t*n+source])sum=sum+weights[row];" in METAL_SOURCE
    assert "#pragma clang fp contract(off)" in METAL_SOURCE and "precise::exp(ex)" in METAL_SOURCE
    assert "isfinite(change)" in METAL_SOURCE and "isfinite(result)" in METAL_SOURCE
    cfg,_,r,b=learning_workload(8,4,torch.device("cpu"))
    cfg,_=condition(cfg,r,b,"pair")
    with pytest.raises(ValueError,match="actual MPS"):NativeMetalLearningCircuit(cfg)


@pytest.fixture
def mps():
    if os.environ.get("CONNECTOME_NATIVE_TEST_DEVICE")!="mps":
        pytest.skip("dedicated actual MPS job required")
    if not torch.backends.mps.is_available():pytest.fail("actual MPS unavailable")
    assert os.environ.get("PYTORCH_ENABLE_MPS_FALLBACK","0")=="0"
    assert os.environ.get("PYTORCH_MPS_FAST_MATH","0")=="0"
    return torch.device("mps")


def compare(cfg,a,b,exact=False):
    assert torch.equal(a.spikes,b.spikes)
    rtol,atol=(0,0) if exact else (1e-4,2e-3)
    for k in ("voltage_mV","adaptation_pA","excitatory_current_pA","inhibitory_current_pA"):
        x,y=getattr(a,k),getattr(b,k)
        torch.testing.assert_close(x,y,rtol=rtol,atol=atol)
        if exact:assert torch.equal(torch.signbit(x),torch.signbit(y))
    _assert_sections(a.final_state.to_sections(cfg),b.final_state.to_sections(cfg),rtol=rtol,atol=atol)


@pytest.mark.parametrize("mode",["pair","reward","competitive"])
@pytest.mark.parametrize("empty",[False,True])
def test_metal_learning_modes_restore(mps,mode,empty):
    cfg,drive,reward,budget=learning_workload(65,20,mps)
    if empty:
        g=cfg.connectivity
        cfg=replace(cfg,connectivity=replace(g,pre_indices=g.pre_indices[:0],post_indices=g.post_indices[:0],
            weights_nS=g.weights_nS[:0],is_inhibitory=g.is_inhibitory[:0]),delay_steps=())
    cfg,signal=condition(cfg,reward,budget,mode)
    base=PreparedLearningCircuit(cfg)
    candidate=NativeMetalLearningCircuit(cfg)
    a=base.simulate(drive,modulator=signal)
    b=candidate.simulate(drive,modulator=signal)
    compare(cfg,a,b)
    assert candidate.last_native_dispatches==20*(2+int(not empty))+1+(
        int((signal!=0).sum()) if mode=="competitive" and not empty else 0)
    first=candidate.simulate(drive[:3],modulator=None if signal is None else signal[:3])
    state=HeterogeneousCircuitState.from_sections(first.final_state.to_sections(cfg),cfg,expected_logical_step=3)
    before=state.to_sections(cfg)
    second=candidate.simulate(drive[3:4],initial_state=state,modulator=None if signal is None else signal[3:4])
    saved=HeterogeneousCircuitState.from_sections(second.final_state.to_sections(cfg),cfg,expected_logical_step=4)
    tail=candidate.simulate(drive[4:],initial_state=saved,modulator=None if signal is None else signal[4:])
    assert torch.equal(torch.cat((first.spikes,second.spikes,tail.spikes)),b.spikes)
    for k in ("voltage_mV","adaptation_pA","excitatory_current_pA","inhibitory_current_pA"):
        torch.testing.assert_close(torch.cat(tuple(getattr(x,k) for x in (first,second,tail))),getattr(b,k),rtol=0,atol=0)
    _assert_sections(tail.final_state.to_sections(cfg),b.final_state.to_sections(cfg),rtol=0,atol=0)
    _assert_sections(before,state.to_sections(cfg),rtol=0,atol=0)


@pytest.mark.parametrize("mode",["pair","reward","competitive"])
def test_metal_learning_threshold(mps,mode):
    cfg,_,reward,budget=learning_workload(128,8,mps)
    cfg,_=condition(cfg,reward,budget,mode)
    ref=PreparedLearningCircuit(cfg);candidate=NativeMetalLearningCircuit(cfg)
    graph=cfg.connectivity
    model=ref._model.initial_state(1,device=graph.device,dtype=graph.dtype)
    current,v,w,ge,gi,exc,inh=threshold_inputs(ref._parameters,(model.voltage_mV,model.adaptation_pA),cfg)
    zero=current.new_zeros(cfg.pending_shape(1))
    start=HeterogeneousCircuitState(ref._capture_neuron(AdExState(v,w),0),
        ConductanceState(ge,gi),zero,zero.clone(),ref.config_fingerprint,ref._learner.initial_state(1))
    signal=None if mode=="pair" else current.new_zeros((1,1))
    a=ref.simulate(current.view(1,1,-1),initial_state=start,modulator=signal)
    b=candidate.simulate(current.view(1,1,-1),initial_state=start,modulator=signal)
    compare(cfg,a,b)
    assert 0<int(a.spikes.sum())<a.spikes.numel()


def test_metal_learning_corruption_and_overflow(mps):
    cfg,drive,reward,budget=learning_workload(32,8,mps)
    cfg,_=condition(cfg,reward,budget,"competitive")
    c=NativeMetalLearningCircuit(cfg)
    first=c.simulate(drive[:1],modulator=torch.zeros((1,1),device=mps)).final_state
    original=first.to_sections(cfg)
    ids=c._native_layout[3];pos=int((ids>=0).nonzero()[0]);old=ids[pos].clone()
    try:
        ids[pos]=cfg.connectivity.edge_count
        with pytest.raises(ValueError,match="chunk rejected"):
            c.simulate(drive[1:3],initial_state=first,modulator=torch.zeros((2,1),device=mps))
    finally:ids[pos]=old
    _assert_sections(original,first.to_sections(cfg),rtol=0,atol=0)
    el=torch.where(c._learner.graph.is_inhibitory,0.,torch.full_like(first.plasticity.eligibility,1e30))
    bad=replace(first,plasticity=replace(first.plasticity,eligibility=el));before=bad.to_sections(cfg)
    with pytest.raises(ValueError,match="chunk rejected"):
        c.simulate(drive[1:4],initial_state=bad,modulator=torch.tensor([[0.],[1e30],[0.]],device=mps))
    _assert_sections(before,bad.to_sections(cfg),rtol=0,atol=0)
    with pytest.raises(ValueError,match="batch one"):
        c.simulate(drive[:1].expand(-1,2,-1),modulator=torch.zeros((1,2),device=mps))
