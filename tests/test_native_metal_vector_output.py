import os
import hashlib
import json
from pathlib import Path
from dataclasses import replace
import pytest
import torch
from core.heterogeneous_adex_circuit import HeterogeneousCircuitState
from core.prepared_heterogeneous_circuit import PreparedLearningCircuit
from evaluation.native_metal_learning_chunk import (METAL_SOURCE, NativeMetalLearningCircuit,
    vector_output_source,checked_edge_group_size,single_pass_projection_source,projection_word_source,
    packed_edge_source,post_factor_source,budget_identity_source,target_block_edge_source,aggregate_edge_validity_source)
from evaluation.native_metal_vector_output import condition_report,validate_report,exact_signed
from evaluation.native_metal_conditional_store import validate_report as previous_validate
from evaluation.native_metal_launch_geometry import GeometryLibrary,validate_report as geometry_validate,paired_selection
from evaluation.native_metal_combined_scale import COMMON
from evaluation.heterogeneous_learning_benchmark import learning_workload,condition
from evaluation.heterogeneous_circuit_benchmark import _assert_sections

def test_vector_source_preserves_all_other_code():
    src=aggregate_edge_validity_source(projection_word_source(
        target_block_edge_source(budget_identity_source(post_factor_source(
            single_pass_projection_source(packed_edge_source(METAL_SOURCE)))),(16,2)),(16,3)))
    new=vector_output_source(src)
    restored=new.replace("device float4* trace [[buffer(6)]]","device float* trace [[buffer(6)]]")
    restored=restored.replace("int out=t*n+i;","int out=t*n+i,stride=steps*n;",1)
    restored=restored.replace("trace[out]=float4(v,w,ec,ic);","trace[out]=v;trace[stride+out]=w;trace[2*stride+out]=ec;trace[3*stride+out]=ic;")
    assert restored==src
    assert new.count("trace[out]=float4(v,w,ec,ic);")==1
    with pytest.raises(RuntimeError):vector_output_source(new)

@pytest.mark.parametrize("value",[0,True,65535,131072])
def test_unsupported_vector_benchmark_scale(value):
    with pytest.raises(ValueError):condition_report(value)

@pytest.mark.parametrize("value",[0,True,128,1024,512.0])
def test_invalid_edge_group_size(value):
    with pytest.raises(ValueError):checked_edge_group_size(value)

def test_constructor_rejects_unsupported_combinations():
    cfg,_,_,_=learning_workload(8,8,torch.device("cpu"))
    assert checked_edge_group_size(256)==256 and checked_edge_group_size(512)==512
    with pytest.raises(TypeError):NativeMetalLearningCircuit(cfg,vector_output=1)
    for option in ({"edge_group_size":512},{"vector_output":True}):
        with pytest.raises(ValueError,match="vector output/edge512"):NativeMetalLearningCircuit(cfg,**option)
    opts=dict(target_block=True,projection_word=True,**COMMON)
    for incompatible in ("paired_trace","ring_mask","shared_arrival","fused_emit_learning","shared_ring_slot","conditional_arrival_store"):
        with pytest.raises(ValueError,match="vector output/edge512"):
            NativeMetalLearningCircuit(cfg,vector_output=True,**opts,**{incompatible:True})

ROOT=Path(__file__).resolve().parents[1]/"evaluation/results"
ARCHIVE={
    "circleci_m4pro_conditional_store_manifest.json":"b8db985fb8633eb3be96074fcb901bba017f9ff2c09dd83737bd50f95fbc10e7",
    "circleci_m4pro_conditional_store.json":"8d196b97d91ccca266b339c415abf52244f421c6aba922f487cb1bb196708555",
}

def test_archived_conditional_store_measurement():
    for filename,digest in ARCHIVE.items():
        assert hashlib.sha256((ROOT/filename).read_bytes()).hexdigest()==digest
    d=json.loads((ROOT/"circleci_m4pro_conditional_store.json").read_text())
    previous_validate(d,65536);assert d["selection"]["selected"]=="base"

def test_vector_report_contract():
    # Schema fixture derived from actual prior measurement, not vector-output evidence.
    import copy
    d=json.loads((ROOT/"circleci_m4pro_conditional_store.json").read_text())
    d["benchmark_kind"]="native_metal_vector_output_v1";d["output_strides"]={"base":1,"vector":4}
    for k in ("exact_native","timing","native_calls","independent_parity","threshold"):
        d[k]["vector"]=d[k].pop("conditional")
    d["sample_orders"]=[[("vector" if k=="conditional" else k) for k in row] for row in d["sample_orders"]]
    d["paired"],d["selection"]=paired_selection(d["timing"],("base","vector"))
    validate_report(d,65536)
    for field in ("exact_native","independent_parity","threshold","timing","native_calls"):
        bad=copy.deepcopy(d);del bad[field]["vector"]
        with pytest.raises(AssertionError):validate_report(bad,65536)
    bad=copy.deepcopy(d);bad["output_strides"]["vector"]=1
    with pytest.raises(AssertionError):validate_report(bad,65536)
    bad=copy.deepcopy(d);bad["geometry"]=[128,256]
    with pytest.raises(AssertionError):validate_report(bad,65536)

@pytest.fixture
def mps():
    if os.environ.get("CONNECTOME_NATIVE_TEST_DEVICE")!="mps":pytest.skip("actual Metal required")
    if not torch.backends.mps.is_available():pytest.fail("actual MPS unavailable")
    return torch.device("mps")

@pytest.mark.parametrize("empty",[False,True])
@pytest.mark.parametrize("skip",[False,True])
@pytest.mark.parametrize("mode",["pair","reward","competitive"])
def test_actual_vector_output_exact(mps,empty,skip,mode):
    cfg,drive,reward,budget=learning_workload(65,25,mps)
    if empty:
        g=cfg.connectivity
        cfg=replace(cfg,connectivity=replace(g,pre_indices=g.pre_indices[:0],post_indices=g.post_indices[:0],
            weights_nS=g.weights_nS[:0],is_inhibitory=g.is_inhibitory[:0]),delay_steps=())
    cfg,signal=condition(cfg,reward,budget,mode)
    opts=dict(target_block=True,projection_word=True,skip_zero_reward=skip,**COMMON)
    baseline=NativeMetalLearningCircuit(cfg,**opts)
    baseline._library=GeometryLibrary(baseline._library,"edge512")
    a=NativeMetalLearningCircuit(cfg,edge_group_size=512,**opts)
    b=NativeMetalLearningCircuit(cfg,vector_output=True,edge_group_size=512,**opts)
    assert b._vector_output and not a._vector_output and a._edge_group_size==b._edge_group_size==512
    first=a.simulate(drive[:9],modulator=None if signal is None else signal[:9]).final_state
    if not empty:
        # A valid signed-zero arrival state must be rewritten if adding +0 changes its bits.
        arr=first.plasticity.arrival_trace.clone();arr[...,::2]=-0.0
        first=replace(first,plasticity=replace(first.plasticity,arrival_trace=arr))
    state=HeterogeneousCircuitState.from_sections(first.to_sections(cfg),cfg,expected_logical_step=9)
    before=state.to_sections(cfg);x=drive[9:];r=None if signal is None else signal[9:]
    p=a.simulate(x,initial_state=state,modulator=r);q=b.simulate(x,initial_state=state,modulator=r)
    exact_signed(cfg,p,q)
    proxy=baseline.simulate(x,initial_state=state,modulator=r)
    exact_signed(cfg,proxy,p)
    for i,field in enumerate(("voltage_mV","adaptation_pA","excitatory_current_pA","inhibitory_current_pA")):
        av,bv=getattr(p,field),getattr(q,field)
        assert av.shape==bv.shape==(x.shape[0],1,65)
        assert av.is_contiguous() and bv.stride(-1)==4 and bv.storage_offset()==i
        assert torch.equal(av.reshape(-1),bv.reshape(-1))
        assert torch.equal(torch.cat([av,av],dim=0),torch.cat([bv,bv],dim=0))
    ref=PreparedLearningCircuit(cfg).simulate(x,initial_state=state,modulator=r)
    assert torch.equal(ref.spikes,q.spikes)
    _assert_sections(ref.final_state.to_sections(cfg),q.final_state.to_sections(cfg),rtol=1e-4,atol=2e-3)
    assert a.last_native_dispatches==b.last_native_dispatches
    _assert_sections(before,state.to_sections(cfg),rtol=0,atol=0)
    recovered=HeterogeneousCircuitState.from_sections(q.final_state.to_sections(cfg),cfg,expected_logical_step=25)
    r2=None if signal is None else signal[:3]
    exact_signed(cfg,a.simulate(drive[:3],initial_state=recovered,modulator=r2),
                 b.simulate(drive[:3],initial_state=recovered,modulator=r2))
    if not empty:
        word=b._packed_edges[0];saved=word[0].clone()
        try:
            word[0]=-1
            with pytest.raises(ValueError,match="chunk rejected"):
                b.simulate(x[:1],initial_state=state,modulator=None if r is None else r[:1])
            _assert_sections(before,state.to_sections(cfg),rtol=0,atol=0)
        finally:word[0]=saved
