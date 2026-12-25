"""Paired FP32 learning-state trace exactness and checkpoint compatibility."""
from dataclasses import replace
import os
import pytest
import torch
from core.prepared_heterogeneous_circuit import PreparedLearningCircuit
from core.heterogeneous_adex_circuit import HeterogeneousCircuitState
from evaluation.heterogeneous_learning_benchmark import learning_workload,condition
from evaluation.heterogeneous_circuit_benchmark import _assert_sections
from evaluation.native_metal_learning_chunk import (METAL_SOURCE,NativeMetalLearningCircuit,
    paired_trace_source,single_pass_projection_source,projection_word_source,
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


def test_paired_trace_source():
    s=target_block_edge_source(budget_identity_source(post_factor_source(
        single_pass_projection_source(packed_edge_source(METAL_SOURCE)))),(16,2))
    s=projection_word_source(s,(16,3))
    c=paired_trace_source(s)
    assert "device float2* arrival" in c and "float2 prior=arrival[j]" in c
    assert "arrival[j]=float2(ar,el)" in c and "mode<1||mode>2" in c
    assert "eligibility[j]" not in c and "prior.y*c[7]" in c
    assert c[c.index("kernel void finish_post_history"):]==s[s.index("kernel void finish_post_history"):]
    assert "atomic_store_explicit" in aggregate_edge_validity_source(c)
    cfg,_,_,_=learning_workload(8,4,torch.device("cpu"))
    with pytest.raises(TypeError):NativeMetalLearningCircuit(cfg,paired_trace=1)
    with pytest.raises(ValueError,match="requires"):NativeMetalLearningCircuit(cfg,paired_trace=True)

@pytest.fixture
def mps():
    if os.environ.get("CONNECTOME_NATIVE_TEST_DEVICE")!="mps":pytest.skip("actual Metal required")
    if not torch.backends.mps.is_available():pytest.fail("actual MPS unavailable")
    return torch.device("mps")

@pytest.mark.parametrize("empty",[False,True])
@pytest.mark.parametrize("skip",[False,True])
@pytest.mark.parametrize("mode",["reward","competitive"])
def test_actual_paired_trace_exact(mps,empty,skip,mode):
    cfg,drive,reward,budget=learning_workload(65,25,mps)
    if empty:
        g=cfg.connectivity
        cfg=replace(cfg,connectivity=replace(g,pre_indices=g.pre_indices[:0],post_indices=g.post_indices[:0],weights_nS=g.weights_nS[:0],is_inhibitory=g.is_inhibitory[:0]),delay_steps=())
    cfg,signal=condition(cfg,reward,budget,mode)
    opts=dict(packed_edge_indices=True,single_pass_projection=True,shared_post_factor=True,budget_identity=True,
              target_major=True,aggregate_edge_validity=True,target_block=True,projection_word=True,skip_zero_reward=skip)
    a=NativeMetalLearningCircuit(cfg,**opts);b=NativeMetalLearningCircuit(cfg,paired_trace=True,**opts)
    assert b._paired_trace and not a._paired_trace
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
    # Reverse direction restore: candidate checkpoint remains canonical.
    recovered=HeterogeneousCircuitState.from_sections(q.final_state.to_sections(cfg),cfg,expected_logical_step=25)
    r2=None if signal is None else signal[:3]
    exact(cfg,a.simulate(drive[:3],initial_state=recovered,modulator=r2),
              b.simulate(drive[:3],initial_state=recovered,modulator=r2))

def test_paired_trace_pair_rule_rejected(mps):
    cfg,d,r,b=learning_workload(8,4,mps);cfg,r=condition(cfg,r,b,"pair")
    with pytest.raises(ValueError,match="reward plasticity"):
        NativeMetalLearningCircuit(cfg,paired_trace=True,target_major=True,shared_post_factor=True)
