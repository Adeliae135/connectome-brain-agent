"""Shared ring slot source and actual MPS full parity."""
from dataclasses import replace
import os
import pytest
import torch
from core.prepared_heterogeneous_circuit import PreparedLearningCircuit
from core.heterogeneous_adex_circuit import HeterogeneousCircuitState
from evaluation.heterogeneous_circuit_benchmark import _assert_sections
from evaluation.heterogeneous_learning_benchmark import learning_workload,condition
from evaluation.native_metal_learning_chunk import METAL_SOURCE,packed_edge_source,single_pass_projection_source,post_factor_source,budget_identity_source,shared_ring_slot_source,ring_step_table,NativeMetalLearningCircuit

def test_shared_ring_slot_source():
    for one in (False,True):
        for packed in (False,True):
            s=packed_edge_source(METAL_SOURCE) if packed else METAL_SOURCE
            if one:s=single_pass_projection_source(s)
            s=budget_identity_source(post_factor_source(s))
            p=shared_ring_slot_source(s)
            assert "(start+t+d-dl)%d" not in p and "(start+t+delay)%d" not in p
            assert "slot=raw>=d?raw-d:raw" in p and "now>0?now-1:d-1" in p
            assert p[p.index("kernel void finish_post_history"):]==s[s.index("kernel void finish_post_history"):]
    with pytest.raises(RuntimeError,match="anchor changed"):
        shared_ring_slot_source(METAL_SOURCE.replace("int slot=(start+t+d-dl)%d;",""))
    cfg,_,_,_=learning_workload(8,4,torch.device("cpu"))
    with pytest.raises(TypeError,match="boolean"):
        NativeMetalLearningCircuit(cfg,shared_ring_slot=1)

def test_ring_step_table():
    for d in (1,2,3,5,7,1024):
        for start in (0,1,d-1,d+1,10**12+3):
            table=ring_step_table(start,19,d,torch.device("cpu"))
            assert table.dtype==torch.int32 and table.is_contiguous()
            assert table.tolist()==[[t,(start+t)%d] for t in range(19)]
    for a,b,c in ((-1,1,1),(0,0,1),(0,2,0),(0,2,1025)):
        with pytest.raises(ValueError,match="domain"):ring_step_table(a,b,c,torch.device("cpu"))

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
def test_ring_slot_actual_mps_exact(mps,mode,empty,packed_edges):
    cfg,drive,reward,budget=learning_workload(65,20,mps)
    if empty:
        g=cfg.connectivity
        cfg=replace(cfg,connectivity=replace(g,pre_indices=g.pre_indices[:0],post_indices=g.post_indices[:0],
            weights_nS=g.weights_nS[:0],is_inhibitory=g.is_inhibitory[:0]),delay_steps=())
    cfg,signal=condition(cfg,reward,budget,mode)
    plain=NativeMetalLearningCircuit(cfg,packed_edge_indices=packed_edges,single_pass_projection=True,shared_post_factor=True,budget_identity=True);packed=NativeMetalLearningCircuit(cfg,packed_edge_indices=packed_edges,single_pass_projection=True,shared_post_factor=True,budget_identity=True,shared_ring_slot=True)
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

def test_ring_slot_corruption_rejected(mps):
    cfg,drive,reward,budget=learning_workload(65,8,mps);cfg,signal=condition(cfg,reward,budget,"competitive")
    c=NativeMetalLearningCircuit(cfg,single_pass_projection=True,shared_post_factor=True,budget_identity=True,shared_ring_slot=True)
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


@pytest.mark.parametrize("d",[1,3,5,7])
@pytest.mark.parametrize("one",[False,True])
def test_ring_slot_odd_ring_and_restore(mps,d,one):
    cfg,drive,reward,budget=learning_workload(65,25,mps)
    cfg=replace(cfg,delay_steps=tuple(1+i%d for i in range(cfg.connectivity.edge_count)))
    assert cfg.max_delay==d
    cfg,signal=condition(cfg,reward,budget,"competitive")
    common=dict(packed_edge_indices=one,single_pass_projection=one,shared_post_factor=True,budget_identity=True)
    base=NativeMetalLearningCircuit(cfg,**common)
    candidate=NativeMetalLearningCircuit(cfg,shared_ring_slot=True,**common)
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
