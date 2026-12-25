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
    conditional_arrival_store_source,single_pass_projection_source,projection_word_source,
    packed_edge_source,post_factor_source,budget_identity_source,target_block_edge_source,aggregate_edge_validity_source)
from evaluation.native_metal_conditional_store import condition_report,validate_report,exact_signed
from evaluation.native_metal_launch_geometry import GeometryLibrary,validate_report as geometry_validate,paired_selection
from evaluation.native_metal_combined_scale import COMMON
from evaluation.heterogeneous_learning_benchmark import learning_workload,condition
from evaluation.heterogeneous_circuit_benchmark import _assert_sections

def test_conditional_source_preserves_all_other_code():
    s=target_block_edge_source(budget_identity_source(post_factor_source(
        single_pass_projection_source(packed_edge_source(METAL_SOURCE)))),(16,2))
    s=aggregate_edge_validity_source(projection_word_source(s,(16,3)))
    new=conditional_arrival_store_source(s)
    restored=new.replace("float prior_arrival=arrival[j];float a=prior_arrival*c[5];","float a=arrival[j]*c[5];")
    restored=restored.replace("float ar=a+event;if(as_type<uint>(prior_arrival)!=as_type<uint>(ar))arrival[j]=ar;","float ar=a+event;arrival[j]=ar;")
    assert restored==s
    assert new.count("as_type<uint>(prior_arrival)") == 1
    assert "if(!ok)atomic_store_explicit(valid,0,memory_order_relaxed);" in new
    with pytest.raises(ValueError):conditional_arrival_store_source(METAL_SOURCE)
    with pytest.raises(RuntimeError):conditional_arrival_store_source(new)

@pytest.mark.parametrize("value",[0,True,65535,131072])
def test_unsupported_store_benchmark_scale(value):
    with pytest.raises(ValueError):condition_report(value)

def test_constructor_rejects_unsupported_combinations():
    cfg,_,_,_=learning_workload(8,8,torch.device("cpu"))
    with pytest.raises(TypeError):NativeMetalLearningCircuit(cfg,conditional_arrival_store=1)
    with pytest.raises(ValueError,match="conditional arrival"):NativeMetalLearningCircuit(cfg,conditional_arrival_store=True)
    opts=dict(target_block=True,projection_word=True,**COMMON)
    for incompatible in ("paired_trace","ring_mask","shared_arrival","fused_emit_learning","shared_ring_slot"):
        with pytest.raises(ValueError,match="conditional arrival"):
            NativeMetalLearningCircuit(cfg,conditional_arrival_store=True,**opts,**{incompatible:True})

ROOT=Path(__file__).resolve().parents[1]/"evaluation/results"
ARCHIVE={
    "circleci_m4pro_geometry_scale_manifest.json":"759cf96a885e3ac9c7075e59a1d385c3a5ffde63222f51149df72106a2d2d265",
    "circleci_m4pro_geometry_scale_4k.json":"047fe76be96926f26279257ebe5de778812b8125eed91be02f81691cb6b46c78",
    "circleci_m4pro_geometry_scale_131k.json":"62ff485a1c7ce460e50c78ef50ad3203b0d897f3dedef73061088960cdaaf450",
}

def test_archived_scale_measurements():
    for filename,digest in ARCHIVE.items():
        assert hashlib.sha256((ROOT/filename).read_bytes()).hexdigest()==digest
    for n,label,selected in [(4096,"4k","edge512"),(131072,"131k","base")]:
        d=json.loads((ROOT/f"circleci_m4pro_geometry_scale_{label}.json").read_text())
        geometry_validate(d,n,True);assert d["selection"]["selected"]==selected

def test_conditional_report_contract():
    # Schema fixture derived from real geometry evidence; not a conditional-store measurement.
    import copy
    d=json.loads((ROOT/"circleci_m4pro_geometry_scale_4k.json").read_text())
    d["benchmark_kind"]="native_metal_conditional_store_v1";d["geometry"]=[128,512]
    for k in ("exact_native","timing","native_calls","independent_parity","threshold"):
        d[k]["conditional"]=d[k].pop("edge512")
    d["sample_orders"]=[[("conditional" if k=="edge512" else k) for k in row] for row in d["sample_orders"]]
    d["paired"],d["selection"]=paired_selection(d["timing"],("base","conditional"))
    validate_report(d,4096)
    for field in ("exact_native","independent_parity","threshold","timing","native_calls"):
        bad=copy.deepcopy(d);del bad[field]["conditional"]
        with pytest.raises(AssertionError):validate_report(bad,4096)
    bad=copy.deepcopy(d);bad["geometry"]=[128,256]
    with pytest.raises(AssertionError):validate_report(bad,4096)
    bad=copy.deepcopy(d);bad["threshold"]["conditional"]["spike_mismatches"]=1
    with pytest.raises(AssertionError):validate_report(bad,4096)

@pytest.fixture
def mps():
    if os.environ.get("CONNECTOME_NATIVE_TEST_DEVICE")!="mps":pytest.skip("actual Metal required")
    if not torch.backends.mps.is_available():pytest.fail("actual MPS unavailable")
    return torch.device("mps")

@pytest.mark.parametrize("empty",[False,True])
@pytest.mark.parametrize("skip",[False,True])
@pytest.mark.parametrize("mode",["pair","reward","competitive"])
def test_actual_conditional_store_exact(mps,empty,skip,mode):
    cfg,drive,reward,budget=learning_workload(65,25,mps)
    if empty:
        g=cfg.connectivity
        cfg=replace(cfg,connectivity=replace(g,pre_indices=g.pre_indices[:0],post_indices=g.post_indices[:0],
            weights_nS=g.weights_nS[:0],is_inhibitory=g.is_inhibitory[:0]),delay_steps=())
    cfg,signal=condition(cfg,reward,budget,mode)
    opts=dict(target_block=True,projection_word=True,skip_zero_reward=skip,**COMMON)
    a=NativeMetalLearningCircuit(cfg,**opts);b=NativeMetalLearningCircuit(cfg,conditional_arrival_store=True,**opts)
    a._library=GeometryLibrary(a._library,"edge512");b._library=GeometryLibrary(b._library,"edge512")
    assert b._conditional_arrival_store and not a._conditional_arrival_store
    first=a.simulate(drive[:9],modulator=None if signal is None else signal[:9]).final_state
    if not empty:
        # A valid signed-zero arrival state must be rewritten if adding +0 changes its bits.
        arr=first.plasticity.arrival_trace.clone();arr[...,::2]=-0.0
        first=replace(first,plasticity=replace(first.plasticity,arrival_trace=arr))
    state=HeterogeneousCircuitState.from_sections(first.to_sections(cfg),cfg,expected_logical_step=9)
    before=state.to_sections(cfg);x=drive[9:];r=None if signal is None else signal[9:]
    p=a.simulate(x,initial_state=state,modulator=r);q=b.simulate(x,initial_state=state,modulator=r)
    exact_signed(cfg,p,q)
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
