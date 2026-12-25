"""Aggregate edge validity and actual MPS full parity."""
from dataclasses import replace
import os
import pytest
import torch
from core.prepared_heterogeneous_circuit import PreparedLearningCircuit
from core.heterogeneous_adex_circuit import HeterogeneousCircuitState
from evaluation.heterogeneous_circuit_benchmark import _assert_sections
from evaluation.heterogeneous_learning_benchmark import learning_workload,condition
from evaluation.native_metal_learning_chunk import METAL_SOURCE,packed_edge_source,single_pass_projection_source,post_factor_source,budget_identity_source,aggregate_edge_validity_source,build_metal_learning,pack_metal_learning_edges,NativeMetalLearningCircuit

def test_aggregate_validity_source():
    for packed in (False,True):
        s=packed_edge_source(METAL_SOURCE) if packed else METAL_SOURCE
        p=aggregate_edge_validity_source(s)
        assert p[:p.index("kernel void update_edge")]==s[:s.index("kernel void update_edge")]
        assert p[p.index("kernel void finish_post_history"):]==s[s.index("kernel void finish_post_history"):]
        edge=p[p.index("kernel void update_edge"):p.index("kernel void finish_post_history")]
        assert "device atomic_int* valid" in edge and "valid[j]" not in edge
        assert "if(!ok)atomic_store_explicit(valid,0,memory_order_relaxed);" in edge
        assert "isfinite(delta)&&isfinite(ar)&&ar>=0.0f" in edge
    with pytest.raises(RuntimeError):aggregate_edge_validity_source(METAL_SOURCE.replace("valid[j]=int(bool(valid[j])&&ok);",""))
    cfg,_,_,_=learning_workload(8,4,torch.device("cpu"))
    with pytest.raises(TypeError):NativeMetalLearningCircuit(cfg,aggregate_edge_validity=1)
    with pytest.raises(ValueError,match="separate edge"):NativeMetalLearningCircuit(cfg,aggregate_edge_validity=True,fused_emit_learning=True)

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
@pytest.mark.parametrize("packed_edges",[False,True])
def test_aggregate_validity_actual_mps_exact(mps,mode,empty,packed_edges):
    cfg,drive,reward,budget=learning_workload(65,20,mps)
    if empty:
        g=cfg.connectivity
        cfg=replace(cfg,connectivity=replace(g,pre_indices=g.pre_indices[:0],post_indices=g.post_indices[:0],
            weights_nS=g.weights_nS[:0],is_inhibitory=g.is_inhibitory[:0]),delay_steps=())
    cfg,signal=condition(cfg,reward,budget,mode)
    common=dict(packed_edge_indices=packed_edges,single_pass_projection=True,shared_post_factor=True,budget_identity=True,target_major=packed_edges)
    plain=NativeMetalLearningCircuit(cfg,**common);packed=NativeMetalLearningCircuit(cfg,aggregate_edge_validity=True,**common)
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

def test_aggregate_validity_corruption_rejected(mps):
    cfg,drive,reward,budget=learning_workload(65,8,mps);cfg,signal=condition(cfg,reward,budget,"competitive")
    c=NativeMetalLearningCircuit(cfg,single_pass_projection=True,shared_post_factor=True,budget_identity=True,target_major=True,aggregate_edge_validity=True)
    s=c.simulate(drive[:1],modulator=signal[:1]).final_state
    before=s.to_sections(cfg);keys=c._native_layout[2];rows=c._native_layout[3]
    index=int((rows>=0).nonzero()[0]);old=keys[index].clone()
    for value in (-1,0 if int(old)!=0 else 1):
        try:
            keys[index]=value
            with pytest.raises(ValueError,match="chunk rejected"):
                c.simulate(drive[1:3],modulator=signal[1:3],initial_state=s)
            _assert_sections(before,s.to_sections(cfg),rtol=0,atol=0)
        finally:keys[index]=old



@pytest.mark.parametrize("fault",["none","domain","arrival","inhibitory","eligibility","mode"])
@pytest.mark.parametrize("packed",[False,True])
def test_direct_edge_latch_monotonic(mps,fault,packed):
    n,d,e,steps=4,2,5,2
    def i(x):return torch.tensor(x,dtype=torch.int32,device=mps)
    def f(x):return torch.tensor(x,dtype=torch.float32,device=mps)
    source=i([0,1,2,3,0]);target=i([2,3,0,1,1]);delay=i([1,2,1,2,2])
    inh=torch.tensor([0,1,0,0,0],dtype=torch.uint8,device=mps)
    sp=torch.ones(n*steps,dtype=torch.uint8,device=mps)
    history=torch.ones(n*d,dtype=torch.uint8,device=mps)
    shape=i([n,d,0,steps,1,e,0]);constants=f([0,0,0,0,0,.97,.93,.99,.07,.021,.015,0,1,0,0])
    original=f([.4]*e);reward=f([0.,1.]);post=f([.1]*n)
    out=[]
    for aggregate in (False,True):
        lib=build_metal_learning(packed,False,False,False,False,False,False,aggregate)
        valid=torch.ones(1 if aggregate else e,dtype=torch.int32,device=mps)
        def execute(t,bad):
            arr=f([.1]*e);weights=original.clone();el=f([0.]*e);dst=target.clone();modes=i([2,2])
            if bad:
                if fault=="domain":dst[0]=n
                elif fault=="arrival":arr[0]=float("inf")
                elif fault=="inhibitory":weights[1]=.9
                elif fault=="eligibility":el[0]=float("nan");modes[0]=1
                elif fault=="mode":modes[0]=3
            idx=(pack_metal_learning_edges(source,delay,inh,n,d),dst) if packed else (source,dst,delay,inh)
            lib.update_edge(sp,history,arr,post,weights,el,original,*idx,reward,valid,shape,constants,i([t]),modes,threads=[e,1,1],group_size=[e,1,1])
            torch.mps.synchronize()
        execute(0,True)
        first=bool((valid==1).all())
        execute(1,False)
        second=bool((valid==1).all())
        out.append((first,second))
    expected=fault=="none"
    assert out==[(expected,expected),(expected,expected)]
