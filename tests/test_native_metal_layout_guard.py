"""Grouped native layout guard: exact outputs and fail-closed metadata."""
from dataclasses import replace
import os
import pytest
import torch
from evaluation.native_metal_learning_chunk import NativeMetalLearningCircuit,native_layout_guard_source,native_layout_guard
from evaluation.heterogeneous_learning_benchmark import learning_workload,condition
from evaluation.heterogeneous_circuit_benchmark import _assert_sections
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


def test_native_layout_guard_source():
    s=native_layout_guard_source(("u8","i32","i64","f32"))
    assert "a2[2*j]==b2[2*j] && a2[2*j+1]==b2[2*j+1]" in s
    assert "a3[j]==b3[j] && as_type<uint>(a3[j])==as_type<uint>(b3[j])" in s
    assert "atomic_store_explicit(ok,0,memory_order_relaxed)" in s
    for k in ((),("bad",),("u8",)*9):
        with pytest.raises(ValueError):native_layout_guard_source(k)
    cfg,_,_,_=learning_workload(8,4,torch.device("cpu"))
    with pytest.raises(TypeError):NativeMetalLearningCircuit(cfg,native_guard=1)
    with pytest.raises(ValueError,match="target-major"):NativeMetalLearningCircuit(cfg,native_guard=True)

@pytest.fixture
def mps():
    if os.environ.get("CONNECTOME_NATIVE_TEST_DEVICE")!="mps":pytest.skip("actual dedicated MPS job required")
    if not torch.backends.mps.is_available():pytest.fail("actual MPS unavailable")
    return torch.device("mps")

@pytest.mark.parametrize("mode",["pair","reward","competitive"])
@pytest.mark.parametrize("empty",[False,True])
def test_native_guard_exact(mps,mode,empty):
    cfg,drive,reward,budget=learning_workload(65,20,mps)
    if empty:
        g=cfg.connectivity
        cfg=replace(cfg,connectivity=replace(g,pre_indices=g.pre_indices[:0],post_indices=g.post_indices[:0],
             weights_nS=g.weights_nS[:0],is_inhibitory=g.is_inhibitory[:0]),delay_steps=())
    cfg,signal=condition(cfg,reward,budget,mode)
    opts=dict(packed_edge_indices=True,single_pass_projection=True,shared_post_factor=True,budget_identity=True,
              target_major=True,aggregate_edge_validity=True,target_block=True)
    a=NativeMetalLearningCircuit(cfg,**opts);b=NativeMetalLearningCircuit(cfg,native_guard=True,**opts)
    initial=a.simulate(drive[:3],modulator=None if signal is None else signal[:3]).final_state
    before=initial.to_sections(cfg);r=None if signal is None else signal[3:]
    q=a.simulate(drive[3:],initial_state=initial,modulator=r)
    p=b.simulate(drive[3:],initial_state=initial,modulator=r)
    exact(cfg,q,p)
    assert a.last_native_guard_dispatches==0 and 1<=b.last_native_guard_dispatches<=3
    assert a.last_native_dispatches==b.last_native_dispatches
    _assert_sections(before,initial.to_sections(cfg),rtol=0,atol=0)

@pytest.mark.parametrize("kind,value",[
    ("u8",255),("i32",-1),("i64",2**40+1),("f32",-0.0),("f32",float("nan"))])
def test_native_guard_fault_rejected(mps,kind,value):
    dt={"u8":torch.uint8,"i32":torch.int32,"i64":torch.int64,"f32":torch.float32}[kind]
    a=torch.zeros(257,dtype=dt,device=mps);b=a.clone()
    pairs=[a.clone() for _ in range(9)];guards=[x.clone() for x in pairs]
    ok,calls=native_layout_guard(pairs,guards);assert bool(ok) and calls==2
    # Earlier and later group failures must survive all other successful checks.
    for i in (0,8):
        pairs[i][256]=value
        ok,calls=native_layout_guard(pairs,guards);assert not bool(ok) and calls==2
        pairs[i][256]=0
        ok,calls=native_layout_guard(pairs,guards);assert bool(ok) and calls==2
    empty=a[:0];ok,calls=native_layout_guard([empty],[empty.clone()]);assert bool(ok) and calls==0

def test_native_guard_corrupt_every_owned_tensor(mps):
    cfg,d,r,b=learning_workload(65,8,mps);cfg,r=condition(cfg,r,b,"competitive")
    c=NativeMetalLearningCircuit(cfg,packed_edge_indices=True,single_pass_projection=True,shared_post_factor=True,
        budget_identity=True,target_major=True,aggregate_edge_validity=True,target_block=True,native_guard=True)
    initial=c.simulate(d[:1],modulator=r[:1]).final_state;before=initial.to_sections(cfg)
    owned=(*c._native_layout,*c._budget_layout,*c._native_endpoints,*c._packed_edges,*c._target_block_bases,
           *c._shared_arrival_tensors,*c._target_major_tensors,c._native_table,c._constants)
    for a in owned:
        if not a.numel():continue
        flat=a.view(-1);old=flat[-1].clone()
        try:
            flat[-1]=1 if float(old)==0 else 0
            with pytest.raises(ValueError,match="chunk rejected"):
                c.simulate(d[1:3],modulator=r[1:3],initial_state=initial)
            _assert_sections(before,initial.to_sections(cfg),rtol=0,atol=0)
        finally:flat[-1]=old
    p=c.simulate(d[1:3],modulator=r[1:3],initial_state=initial);assert p.final_state is not None
