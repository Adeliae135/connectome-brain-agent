"""Target-major layout and actual MPS full parity."""
from dataclasses import replace
import os
import pytest
import torch
from core.prepared_heterogeneous_circuit import PreparedLearningCircuit
from core.heterogeneous_adex_circuit import HeterogeneousCircuitState
from evaluation.heterogeneous_circuit_benchmark import _assert_sections
from evaluation.heterogeneous_learning_benchmark import learning_workload,condition
from evaluation.native_metal_learning_chunk import METAL_SOURCE,packed_edge_source,single_pass_projection_source,post_factor_source,budget_identity_source,target_major_permutation,remap_edge_rows,NativeMetalLearningCircuit

def test_stable_target_major_order():
    x=torch.tensor([2,2,1,0,1,2],dtype=torch.int32)
    order,inverse=target_major_permutation(x,3)
    assert order.tolist()==[3,2,4,0,1,5]
    assert inverse.tolist()==[3,4,1,0,2,5]
    rows=torch.tensor([5,-1,2,0,1,4,3],dtype=torch.int32)
    assert remap_edge_rows(rows,order,inverse).tolist()==[5,-1,1,3,4,2,0]
    with pytest.raises(ValueError):target_major_permutation(torch.tensor([3]),3)
    with pytest.raises(ValueError):remap_edge_rows(torch.tensor([0,0,1,2,3,4],dtype=torch.int32),order,inverse)
    empty,rev=target_major_permutation(torch.empty(0,dtype=torch.int32),3)
    assert remap_edge_rows(torch.tensor([-1],dtype=torch.int32),empty,rev).tolist()==[-1]
    cfg,_,_,_=learning_workload(8,4,torch.device("cpu"))
    with pytest.raises(TypeError,match="boolean"):NativeMetalLearningCircuit(cfg,target_major=1)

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
def test_target_major_actual_mps_exact(mps,mode,empty,packed_edges):
    cfg,drive,reward,budget=learning_workload(65,20,mps)
    if empty:
        g=cfg.connectivity
        cfg=replace(cfg,connectivity=replace(g,pre_indices=g.pre_indices[:0],post_indices=g.post_indices[:0],
            weights_nS=g.weights_nS[:0],is_inhibitory=g.is_inhibitory[:0]),delay_steps=())
    cfg,signal=condition(cfg,reward,budget,mode)
    plain=NativeMetalLearningCircuit(cfg,packed_edge_indices=packed_edges,single_pass_projection=True,shared_post_factor=True,budget_identity=True);packed=NativeMetalLearningCircuit(cfg,packed_edge_indices=packed_edges,single_pass_projection=True,shared_post_factor=True,budget_identity=True,target_major=True)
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

def test_target_major_corruption_rejected(mps):
    cfg,drive,reward,budget=learning_workload(65,8,mps);cfg,signal=condition(cfg,reward,budget,"competitive")
    c=NativeMetalLearningCircuit(cfg,single_pass_projection=True,shared_post_factor=True,budget_identity=True,target_major=True)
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


def test_target_major_permutation_corruption(mps):
    cfg,drive,reward,budget=learning_workload(65,8,mps);cfg,signal=condition(cfg,reward,budget,"competitive")
    c=NativeMetalLearningCircuit(cfg,target_major=True,packed_edge_indices=True)
    s=c.simulate(drive[:1],modulator=signal[:1]).final_state;before=s.to_sections(cfg)
    for t in c._target_major_tensors[:2]:
        old=t[0].clone()
        try:
            t[0]=-1
            with pytest.raises(ValueError,match="chunk rejected"):
                c.simulate(drive[1:3],modulator=signal[1:3],initial_state=s)
            _assert_sections(before,s.to_sections(cfg),rtol=0,atol=0)
        finally:t[0]=old
