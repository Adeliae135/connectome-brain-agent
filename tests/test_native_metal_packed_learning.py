"""CPU packing and actual MPS exact native/reference gates."""
from dataclasses import replace
import os
import pytest
import torch
from core.prepared_heterogeneous_circuit import PreparedLearningCircuit
from core.heterogeneous_adex_circuit import HeterogeneousCircuitState
from evaluation.heterogeneous_circuit_benchmark import _assert_sections
from evaluation.heterogeneous_learning_benchmark import learning_workload,condition
from evaluation.native_metal_learning_chunk import METAL_SOURCE,packed_edge_source,pack_metal_learning_edges,NativeMetalLearningCircuit

def test_packed_source():
    p=packed_edge_source(METAL_SOURCE)
    assert p[:p.index("kernel void update_edge")]==METAL_SOURCE[:METAL_SOURCE.index("kernel void update_edge")]
    assert p[p.index("kernel void finish_post_history"):]==METAL_SOURCE[METAL_SOURCE.index("kernel void finish_post_history"):]
    assert "if(word<0){valid[j]=0;return;}" in p and "dl=((word>>20)&1023)+1" in p
    assert "inh=bool((word>>30)&1)" in p
    assert "if(i<0||i>=n||k<0||k>=n||dl<1||dl>d" in p
    with pytest.raises(RuntimeError,match="anchor changed"):packed_edge_source(METAL_SOURCE.replace("int i=source[j],k=target[j],dl=delay[j],mode=modes[t];",""))

def test_packed_index_roundtrip_and_bounds():
    src=torch.tensor([0,1,2**20-1,2**20-1],dtype=torch.int32)
    dl=torch.tensor([1,2,1024,1024],dtype=torch.int32)
    inh=torch.tensor([False,True,False,True])
    x=pack_metal_learning_edges(src,dl,inh,2**20,1024)
    assert x.dtype==torch.int32 and x.is_contiguous() and int(x[-1])==2**31-1
    assert torch.equal(x&1048575,src) and torch.equal(((x>>20)&1023)+1,dl)
    assert torch.equal(((x>>30)&1).bool(),inh)
    assert pack_metal_learning_edges(src[:0],dl[:0],inh[:0],2**20,1024).numel()==0
    for bad,dd,ii in ((torch.tensor([-1]),torch.tensor([1]),torch.tensor([0],dtype=torch.uint8)),
                       (torch.tensor([2**20]),torch.tensor([1]),torch.tensor([0],dtype=torch.uint8)),
                       (torch.tensor([0]),torch.tensor([0]),torch.tensor([0],dtype=torch.uint8)),
                       (torch.tensor([0]),torch.tensor([1025]),torch.tensor([0],dtype=torch.uint8)),
                       (torch.tensor([0]),torch.tensor([1]),torch.tensor([2],dtype=torch.uint8))):
        with pytest.raises(ValueError,match="canonical bounds"):pack_metal_learning_edges(bad,dd,ii,2**20,1024)
    with pytest.raises(ValueError,match="domain"):pack_metal_learning_edges(src,dl,inh,2**20+1,1024)
    with pytest.raises(ValueError,match="metadata"):pack_metal_learning_edges(src.float(),dl,inh,2**20,1024)

@pytest.fixture
def mps():
    if os.environ.get("CONNECTOME_NATIVE_TEST_DEVICE")!="mps":pytest.skip("actual dedicated MPS job required")
    if not torch.backends.mps.is_available():pytest.fail("actual MPS unavailable")
    return torch.device("mps")

def exact(cfg,a,b):
    for field in ("spikes","voltage_mV","adaptation_pA","excitatory_current_pA","inhibitory_current_pA"):
        x,y=getattr(a,field),getattr(b,field)
        assert torch.equal(x,y)
        if x.is_floating_point():assert torch.equal(torch.signbit(x),torch.signbit(y))
    for k in ("arrival_trace","post_trace","weights_nS","spike_history","eligibility"):
        x,y=getattr(a.final_state.plasticity,k,None),getattr(b.final_state.plasticity,k,None)
        if x is None:
            assert y is None;continue
        assert torch.equal(x,y)
        if x.is_floating_point():assert torch.equal(torch.signbit(x),torch.signbit(y))
    _assert_sections(a.final_state.to_sections(cfg),b.final_state.to_sections(cfg),rtol=0,atol=0)

@pytest.mark.parametrize("mode",["pair","reward","competitive"])
@pytest.mark.parametrize("empty",[False,True])
def test_packed_actual_mps_exact(mps,mode,empty):
    cfg,drive,reward,budget=learning_workload(65,20,mps)
    if empty:
        g=cfg.connectivity
        cfg=replace(cfg,connectivity=replace(g,pre_indices=g.pre_indices[:0],post_indices=g.post_indices[:0],
            weights_nS=g.weights_nS[:0],is_inhibitory=g.is_inhibitory[:0]),delay_steps=())
    cfg,signal=condition(cfg,reward,budget,mode)
    plain=NativeMetalLearningCircuit(cfg);packed=NativeMetalLearningCircuit(cfg,packed_edge_indices=True)
    first=plain.simulate(drive[:3],modulator=None if signal is None else signal[:3]).final_state
    restored=HeterogeneousCircuitState.from_sections(first.to_sections(cfg),cfg,expected_logical_step=3)
    before=restored.to_sections(cfg);x=drive[3:];r=None if signal is None else signal[3:]
    a=plain.simulate(x,initial_state=restored,modulator=r);b=packed.simulate(x,initial_state=restored,modulator=r)
    exact(cfg,a,b)
    ref=PreparedLearningCircuit(cfg).simulate(x,initial_state=restored,modulator=r)
    assert torch.equal(ref.spikes,b.spikes)
    for k in ("voltage_mV","adaptation_pA","excitatory_current_pA","inhibitory_current_pA"):
        torch.testing.assert_close(getattr(ref,k),getattr(b,k),rtol=1e-4,atol=2e-3)
    _assert_sections(ref.final_state.to_sections(cfg),b.final_state.to_sections(cfg),rtol=1e-4,atol=2e-3)
    assert plain.last_native_dispatches==packed.last_native_dispatches
    step=packed.simulate(x[:1],initial_state=restored,modulator=None if r is None else r[:1])
    plain_step=plain.simulate(x[:1],initial_state=restored,modulator=None if r is None else r[:1])
    exact(cfg,plain_step,step)
    saved=HeterogeneousCircuitState.from_sections(step.final_state.to_sections(cfg),cfg,expected_logical_step=4)
    tail=packed.simulate(x[1:],initial_state=saved,modulator=None if r is None else r[1:])
    base_tail=plain.simulate(x[1:],initial_state=plain_step.final_state,modulator=None if r is None else r[1:])
    exact(cfg,base_tail,tail)
    _assert_sections(before,restored.to_sections(cfg),rtol=0,atol=0)

def test_packed_corruption_rejected(mps):
    cfg,drive,reward,budget=learning_workload(65,8,mps);cfg,signal=condition(cfg,reward,budget,"competitive")
    c=NativeMetalLearningCircuit(cfg,packed_edge_indices=True)
    s=c.simulate(drive[:1],modulator=signal[:1]).final_state
    before=s.to_sections(cfg);words=c._packed_edges[0];old=words[0].clone()
    for value in (-1,0 if int(old)!=0 else 1):
        try:
            words[0]=value
            with pytest.raises(ValueError,match="chunk rejected"):c.simulate(drive[1:3],modulator=signal[1:3],initial_state=s)
            _assert_sections(before,s.to_sections(cfg),rtol=0,atol=0)
        finally:words[0]=old
