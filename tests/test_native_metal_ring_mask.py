"""Power-of-two ring mask exactness across wraparound, learning and restore."""
from dataclasses import replace
import os
import pytest
import torch
from core.prepared_heterogeneous_circuit import PreparedLearningCircuit
from core.heterogeneous_adex_circuit import HeterogeneousCircuitState
from evaluation.heterogeneous_learning_benchmark import learning_workload,condition
from evaluation.heterogeneous_circuit_benchmark import _assert_sections
from evaluation.native_metal_learning_chunk import (METAL_SOURCE,NativeMetalLearningCircuit,
    ring_mask_source,power_two_ring_size,single_pass_projection_source,projection_word_source,
    packed_edge_source,post_factor_source,budget_identity_source,target_block_edge_source,aggregate_edge_validity_source)
def exact(cfg,a,b):
    for field in ("spikes","voltage_mV","adaptation_pA","excitatory_current_pA","inhibitory_current_pA"):
        x,y=getattr(a,field),getattr(b,field)
        assert torch.equal(x,y)
        if x.is_floating_point():assert torch.equal(torch.signbit(x),torch.signbit(y))
    for k in ("arrival_trace","post_trace","weights_nS","spike_history","eligibility"):
        x,y=getattr(a.final_state.plasticity,k,None),getattr(b.final_state.plasticity,k,None)
        if x is None:assert y is None;continue
        assert torch.equal(x,y)
        if x.is_floating_point():assert torch.equal(torch.signbit(x),torch.signbit(y))
    _assert_sections(a.final_state.to_sections(cfg),b.final_state.to_sections(cfg),rtol=0,atol=0)


def test_ring_mask_source_and_integer_domain():
    s=aggregate_edge_validity_source(target_block_edge_source(budget_identity_source(post_factor_source(
        single_pass_projection_source(packed_edge_source(METAL_SOURCE)))),(16,2)))
    s=projection_word_source(s,(16,3))
    for d in (1,2,4,8,16,32,64,128,256,512,1024):
        assert power_two_ring_size(d)
        c=ring_mask_source(s,d)
        assert "%d" not in c
        for x in ("start+t","start+t-1","start+t+delay","start+t+d-dl"):
            assert f"(({x})&{d-1})" in c
        for start in range(d):
            for t in (0,1,2,127,999999):
                assert (start+t)%d==((start+t)&(d-1))
                if t:assert (start+t-1)%d==((start+t-1)&(d-1))
                for delay in (1,max(1,d//2),d):
                    assert (start+t+delay)%d==((start+t+delay)&(d-1))
                    assert (start+t+d-delay)%d==((start+t+d-delay)&(d-1))
    for d in (0,-1,3,5,1025,2048,True):
        assert not power_two_ring_size(d)
        with pytest.raises(ValueError):ring_mask_source(s,d)
    cfg,_,_,_=learning_workload(8,4,torch.device("cpu"))
    cfg=replace(cfg,delay_steps=tuple(1+i%3 for i in range(cfg.connectivity.edge_count)))
    with pytest.raises(TypeError):NativeMetalLearningCircuit(cfg,ring_mask=1)
    with pytest.raises(ValueError,match="power-of-two"):NativeMetalLearningCircuit(cfg,ring_mask=True)

@pytest.fixture
def mps():
    if os.environ.get("CONNECTOME_NATIVE_TEST_DEVICE")!="mps":pytest.skip("actual Metal required")
    if not torch.backends.mps.is_available():pytest.fail("actual MPS unavailable")
    return torch.device("mps")

@pytest.mark.parametrize("d",[1,2,4,8])
@pytest.mark.parametrize("mode",["pair","reward","competitive"])
def test_actual_ring_mask_exact(mps,d,mode):
    cfg,drive,reward,budget=learning_workload(65,25,mps)
    cfg=replace(cfg,delay_steps=tuple(1+i%d for i in range(cfg.connectivity.edge_count)))
    cfg,signal=condition(cfg,reward,budget,mode)
    assert cfg.max_delay==d
    opts=dict(packed_edge_indices=True,single_pass_projection=True,shared_post_factor=True,budget_identity=True,
              target_major=True,aggregate_edge_validity=True,target_block=True,projection_word=True)
    a=NativeMetalLearningCircuit(cfg,**opts);b=NativeMetalLearningCircuit(cfg,ring_mask=True,**opts)
    assert b._ring_mask_size==d and a._ring_mask_size is None
    first=a.simulate(drive[:9],modulator=None if signal is None else signal[:9]).final_state
    state=HeterogeneousCircuitState.from_sections(first.to_sections(cfg),cfg,expected_logical_step=9)
    before=state.to_sections(cfg);x=drive[9:];r=None if signal is None else signal[9:]
    p=a.simulate(x,initial_state=state,modulator=r);q=b.simulate(x,initial_state=state,modulator=r)
    exact(cfg,p,q)
    ref=PreparedLearningCircuit(cfg).simulate(x,initial_state=state,modulator=r)
    assert torch.equal(ref.spikes,q.spikes)
    for k in ("voltage_mV","adaptation_pA","excitatory_current_pA","inhibitory_current_pA"):
        torch.testing.assert_close(getattr(ref,k),getattr(q,k),rtol=1e-4,atol=2e-3)
    _assert_sections(ref.final_state.to_sections(cfg),q.final_state.to_sections(cfg),rtol=1e-4,atol=2e-3)
    assert a.last_native_dispatches==b.last_native_dispatches
    _assert_sections(before,state.to_sections(cfg),rtol=0,atol=0)
