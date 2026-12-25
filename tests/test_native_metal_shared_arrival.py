"""Shared arrival source and exact grouping and actual MPS full parity."""
from dataclasses import replace
import os
import pytest
import torch
from core.prepared_heterogeneous_circuit import PreparedLearningCircuit
from core.heterogeneous_adex_circuit import HeterogeneousCircuitState
from evaluation.heterogeneous_circuit_benchmark import _assert_sections
from evaluation.heterogeneous_learning_benchmark import learning_workload,condition
from evaluation.native_metal_learning_chunk import METAL_SOURCE,packed_edge_source,single_pass_projection_source,post_factor_source,budget_identity_source,dense_arrival_layout,compress_arrival,shared_arrival_source,NativeMetalLearningCircuit

def test_shared_arrival_shader_source():
    for packed in (False,True):
        for post in (False,True):
            s=packed_edge_source(METAL_SOURCE) if packed else METAL_SOURCE
            if post:s=post_factor_source(s)
            s=budget_identity_source(single_pass_projection_source(s))
            p=shared_arrival_source(s)
            assert "float a=arrival_groups[group]*c[5];" in p
            assert "float ar=arrival[group];" in p and "float a=decayed_groups[group]" in p
            assert "isfinite(delta)&&isfinite(ar)&&ar>=0.0f" in p
            assert p[p.index("kernel void finish_post_history"):]==s[s.index("kernel void finish_post_history"):]
    with pytest.raises(RuntimeError):shared_arrival_source(METAL_SOURCE.replace("float ar=a+event;arrival[j]=ar;",""))
    cfg,_,_,_=learning_workload(8,4,torch.device("cpu"))
    with pytest.raises(TypeError):NativeMetalLearningCircuit(cfg,shared_arrival=1)

def test_dense_arrival_layout_and_sign():
    source=torch.tensor([1,0,1,2]);delay=torch.tensor([3,1,3,2])
    g,r,p=dense_arrival_layout(source,delay,3,3)
    assert g.tolist()==[7,0,7,5] and int(p.sum())==3
    x=torch.tensor([[.3,-0.,.3,.1]])
    packed=compress_arrival(x,g,r,p)
    assert torch.equal(packed.index_select(1,g),x) and torch.equal(torch.signbit(packed.index_select(1,g)),torch.signbit(x))
    for bad in (torch.tensor([[.3,0.,.4,.1]]),torch.tensor([[-0.,0.,0.,.1]])):
        with pytest.raises(ValueError,match="not exactly factorable"):compress_arrival(bad,g,r,p)
    with pytest.raises(ValueError):dense_arrival_layout(source,delay,3,2)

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
def test_shared_arrival_actual_mps_exact(mps,mode,empty,packed_edges):
    cfg,drive,reward,budget=learning_workload(65,20,mps)
    if empty:
        g=cfg.connectivity
        cfg=replace(cfg,connectivity=replace(g,pre_indices=g.pre_indices[:0],post_indices=g.post_indices[:0],
            weights_nS=g.weights_nS[:0],is_inhibitory=g.is_inhibitory[:0]),delay_steps=())
    cfg,signal=condition(cfg,reward,budget,mode)
    plain=NativeMetalLearningCircuit(cfg,packed_edge_indices=packed_edges,single_pass_projection=True,shared_post_factor=True,budget_identity=True,target_major=packed_edges);packed=NativeMetalLearningCircuit(cfg,packed_edge_indices=packed_edges,single_pass_projection=True,shared_post_factor=True,budget_identity=True,target_major=packed_edges,shared_arrival=True)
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

def test_shared_arrival_corruption_rejected(mps):
    cfg,drive,reward,budget=learning_workload(65,8,mps);cfg,signal=condition(cfg,reward,budget,"competitive")
    c=NativeMetalLearningCircuit(cfg,single_pass_projection=True,shared_post_factor=True,budget_identity=True,target_major=True,shared_arrival=True)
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



@pytest.mark.parametrize("signed_zero",[False,True])
def test_nonfactorable_checkpoint_rejected(mps,signed_zero):
    cfg,drive,reward,budget=learning_workload(65,8,mps);cfg,signal=condition(cfg,reward,budget,"competitive")
    baseline=NativeMetalLearningCircuit(cfg)
    c=NativeMetalLearningCircuit(cfg,target_major=True,packed_edge_indices=True,shared_arrival=True)
    s=baseline.simulate(drive[:1],modulator=signal[:1]).final_state
    pre=cfg.connectivity.pre_indices.cpu().tolist()
    seen={}
    for j,key in enumerate(zip(pre,cfg.delay_steps,strict=True)):
        if key in seen:other=seen[key];break
        seen[key]=j
    else:pytest.fail("fixture needs repeated source/delay")
    arr=s.plasticity.arrival_trace.clone()
    if signed_zero:
        arr[0,other]=0.;arr[0,j]=-0.
    else:arr[0,j]=arr[0,other]+1.
    bad=replace(s,plasticity=replace(s.plasticity,arrival_trace=arr))
    before=bad.to_sections(cfg)
    # Canonical dense path supports this valid per-edge state.
    baseline.simulate(drive[1:2],modulator=signal[1:2],initial_state=bad)
    with pytest.raises(ValueError,match="not exactly factorable"):
        c.simulate(drive[1:2],modulator=signal[1:2],initial_state=bad)
    _assert_sections(before,bad.to_sections(cfg),rtol=0,atol=0)

def test_arrival_mapping_corruption(mps):
    cfg,drive,reward,budget=learning_workload(65,8,mps);cfg,signal=condition(cfg,reward,budget,"competitive")
    c=NativeMetalLearningCircuit(cfg,shared_arrival=True)
    s=c.simulate(drive[:1],modulator=signal[:1]).final_state;before=s.to_sections(cfg)
    group=c._shared_arrival_tensors[0];old=group[0].clone()
    try:
        group[0]=-1
        with pytest.raises(ValueError,match="chunk rejected"):
            c.simulate(drive[1:3],modulator=signal[1:3],initial_state=s)
        _assert_sections(before,s.to_sections(cfg),rtol=0,atol=0)
    finally:group[0]=old

@pytest.mark.parametrize("d",[1,3,5,7])
@pytest.mark.parametrize("one",[False,True])
def test_shared_arrival_odd_ring_and_restore(mps,d,one):
    cfg,drive,reward,budget=learning_workload(65,25,mps)
    cfg=replace(cfg,delay_steps=tuple(1+i%d for i in range(cfg.connectivity.edge_count)))
    assert cfg.max_delay==d
    cfg,signal=condition(cfg,reward,budget,"competitive")
    common=dict(packed_edge_indices=one,single_pass_projection=one,shared_post_factor=True,budget_identity=True,target_major=one)
    base=NativeMetalLearningCircuit(cfg,**common)
    candidate=NativeMetalLearningCircuit(cfg,shared_arrival=True,**common)
    prefix=base.simulate(drive[:9],modulator=signal[:9]).final_state
    restored=HeterogeneousCircuitState.from_sections(prefix.to_sections(cfg),cfg,expected_logical_step=9)
    before=restored.to_sections(cfg)
    a=base.simulate(drive[9:],modulator=signal[9:],initial_state=restored)
    b=candidate.simulate(drive[9:],modulator=signal[9:],initial_state=restored)
    exact(cfg,a,b)
    ref=PreparedLearningCircuit(cfg).simulate(drive[9:],modulator=signal[9:],initial_state=restored)
    assert torch.equal(ref.spikes,b.spikes)
    _assert_sections(ref.final_state.to_sections(cfg),b.final_state.to_sections(cfg),rtol=1e-4,atol=2e-3)
    _assert_sections(before,restored.to_sections(cfg),rtol=0,atol=0)
