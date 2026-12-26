import copy
import os
import math
import struct
import pytest
import torch
from evaluation.native_metal_learning_chunk import (
    NativeMetalLearningCircuit,METAL_SOURCE,single_pass_projection_source,
    post_factor_source,projection_word_source,compact_neuron_parameter_source,
    conditional_projection_store_source,build_metal_learning)
from evaluation.native_metal_large_sparse import create_sparse_workload,N
from evaluation.native_metal_combined_scale import COMMON
from evaluation.native_metal_conditional_projection_store import planning_projection_store,condition_report
from evaluation.native_metal_streamed_drive import make_chunk
from evaluation.native_metal_vector_output import exact_signed
from evaluation.native_metal_tiled_validation import cpu_sections,assert_exact_sections
from evaluation.heterogeneous_learning_benchmark import _check_prepared
from core.learning_execution import prepare_learning_circuit
from core.heterogeneous_adex_circuit import HeterogeneousCircuitState

def test_projection_store_shader_only_changes_two_writes():
    original=compact_neuron_parameter_source(
        projection_word_source(post_factor_source(single_pass_projection_source(METAL_SOURCE)),(18,3)),5)
    changed=conditional_projection_store_source(original)
    i,j=original.index("kernel void emit_project("),original.index("inline float clip_local")
    u,v=changed.index("kernel void emit_project("),changed.index("inline float clip_local")
    assert original[:i]==changed[:u] and original[j:]==changed[v:]
    assert changed[u:v].count("if(as_type<uint>(before)!=as_type<uint>(next))ring[pos]=next;")==2
    restored=changed[u:v].replace("float before=ring[pos];float next=before+sum;","float next=ring[pos]+sum;").replace(
        "if(as_type<uint>(before)!=as_type<uint>(next))ring[pos]=next;","ring[pos]=next;")
    assert restored==original[i:j]
    bad=original.replace("ring[pos]=next;","ring[pos]=sum;",1)
    with pytest.raises(RuntimeError):conditional_projection_store_source(bad)
    p=planning_projection_store(N)
    assert p["ledger"]["two_intrinsic_dictionaries_and_guards"]==4*(5*40+4*N)
    assert p["plasticity_elements"]==7602176 and p["pending_elements"]==2097152

def test_compiler_path_really_applies_store_flag(monkeypatch):
    # Synthetic source test, not a hardware execution test.
    monkeypatch.setattr(torch.mps,"compile_shader",lambda source:source,raising=False)
    flags=dict(packed_edge_indices=True,single_pass_projection=True,shared_post_factor=True,
        budget_identity=True,aggregate_edge_validity=True,target_block_bits=(18,2),
        projection_word_bits=(18,3),compact_neuron_count=5)
    build_metal_learning.cache_clear()
    try:
        old=build_metal_learning(**flags)
        new=build_metal_learning(**flags,conditional_projection_store=True)
        assert old!=new and new==conditional_projection_store_source(old)
        with pytest.raises(ValueError,match="requires exact intrinsic dictionary"):
            build_metal_learning(conditional_projection_store=True)
    finally:build_metal_learning.cache_clear()


def test_bit_identity_preserves_signed_zero_and_invalid_checks():
    def bits(x):return struct.pack("<f",x)
    def fp32(x):return struct.unpack("<f",bits(x))[0]
    def check(a,total):
        nxt=fp32(a+total)
        valid=math.isfinite(total) and total>=0.0 and math.isfinite(nxt) and nxt>=0.0
        retained=nxt if bits(nxt)!=bits(a) else a
        assert bits(retained)==bits(nxt)
        return valid,bits(a)!=bits(nxt)
    assert check(0.0,0.0)==(True,False)
    assert check(-0.0,0.0)==(True,True)
    assert check(1.0,0.0)==(True,False)
    assert check(1.0,2.0)==(True,True)
    assert check(-1.0,0.0)==(False,False)
    assert not check(float("inf"),0.0)[0]
    assert not check(0.0,float("nan"))[0]

def test_actual_mps_conditional_projection_store():
    if os.environ.get("CONNECTOME_NATIVE_TEST_DEVICE")!="mps":pytest.skip("actual Metal required")
    if not torch.backends.mps.is_available():pytest.fail("actual MPS unavailable")
    dev=torch.device("mps");cfg,base=create_sparse_workload(4096,dev)
    common=dict(target_block=True,projection_word=True,edge_group_size=256,
        compact_neuron_parameters=True,**COMMON)
    old=NativeMetalLearningCircuit(cfg,**common)
    native=NativeMetalLearningCircuit(cfg,conditional_projection_store=True,**common)
    ref=prepare_learning_circuit(cfg)
    x,r=make_chunk(base,0,33,dev)
    a=old.simulate(x,modulator=r);b=native.simulate(x,modulator=r)
    exact_signed(cfg,a,b)
    assert_exact_sections(cpu_sections(a.final_state.to_sections(cfg)),cpu_sections(b.final_state.to_sections(cfg)))
    _check_prepared(ref.simulate(x,modulator=r),b,cfg)
    start=old.simulate(x[:9],modulator=r[:9])
    sections=start.final_state.to_sections(cfg)
    from core.heterogeneous_adex_circuit import SECTION
    for key in ("pending_excitatory_nS","pending_inhibitory_nS"):
        q=sections[SECTION][key];zeros=q==0
        assert bool(zeros.any());q[zeros]=-0.0
        assert bool(torch.signbit(q[zeros]).all())
    restored=HeterogeneousCircuitState.from_sections(sections,cfg,expected_logical_step=9)
    ca=old.simulate(x[9:],initial_state=restored,modulator=r[9:])
    cb=native.simulate(x[9:],initial_state=restored,modulator=r[9:])
    exact_signed(cfg,ca,cb)
    assert_exact_sections(cpu_sections(ca.final_state.to_sections(cfg)),cpu_sections(cb.final_state.to_sections(cfg)))
    # No silent acceptance outside the already qualified intrinsic profile.
    with pytest.raises(ValueError,match="requires exact intrinsic dictionary"):
        NativeMetalLearningCircuit(cfg,conditional_projection_store=True)
    with pytest.raises(TypeError):
        NativeMetalLearningCircuit(cfg,conditional_projection_store=1,**common)


def test_projection_store_report_schema_preserves_full_reference():
    from evaluation.native_metal_conditional_projection_store import validate_report,STEPS,CHUNK
    from evaluation.native_metal_combined_scale import expected_calls
    from evaluation.native_metal_launch_geometry import paired_selection,sample_orders
    # Synthetic validator fixture only; not speed evidence.
    plan=planning_projection_store(N)
    d={"benchmark_kind":"native_metal_conditional_projection_store_v1","status":"complete",
       "environment":{"device_type":"mps","mps_available":True},"condition":condition_report(N),
       "geometry":[128,256],"store_profiles":{"base":False,"conditional":True},"intrinsic_table":{"original_bytes":40*N,"dictionary_bytes":5*40+4*N,"unique_rows":5,"original_table_retained":True},
       "preflight":dict(plan,allowed=True,host_available_bytes=plan["required_bytes"],
                        mps_recommended_bytes=plan["required_bytes"],mps_driver_allocated_bytes=0),
       "input_exact":{"drive_positions":N*STEPS,"reward_positions":STEPS,"positive":64,"negative":64},
       "exact_native":{},"timing":{},"native_calls":{},"independent_parity":{},"threshold":{},
       "native_exact_checkpoint":"passed","sample_orders":sample_orders(("base","conditional"))}
    for k,seconds in (("base",1.0),("conditional",.9)):
        d["exact_native"][k]={"full_outputs":"passed","checkpoint":"passed","spike_positions":N*STEPS,
                              "analog_positions":4*N*STEPS,"native_calls":expected_calls(STEPS,CHUNK,1)}
        d["timing"][k]={"samples_seconds":[seconds]*5,"median_seconds":seconds,"steps_s":STEPS/seconds,
                        "neuron_steps_s":N*STEPS/seconds}
        d["native_calls"][k]=expected_calls(STEPS,CHUNK,6)
        d["independent_parity"][k]={"full_checkpoint_parity":"passed","checkpoint_restore_continuation":"passed",
          "spike_mismatches":0,"spikes":1,"changed_batch_edges":1,"compared_spike_positions":N*STEPS,
          "compared_analog_positions":4*N*STEPS,"native_chunks":2,"reference_tiles":16,
          "checkpoint_tensor_bytes":1,"max_native_trace_bytes":N*CHUNK*17,"max_reference_trace_bytes":N*64*17,
          "max_simultaneous_trace_bytes":N*(CHUNK+64)*17}
        d["threshold"][k]={"spikes":116508,"spike_mismatches":0,"max_abs_voltage_error":0.,"checkpoint":"passed"}
    d["paired"],d["selection"]=paired_selection(d["timing"],("base","conditional"))
    validate_report(d,N)
    for mut in (lambda x:x["independent_parity"]["conditional"].update(compared_analog_positions=0),
                lambda x:x["exact_native"]["conditional"].update(checkpoint="failed"),
                lambda x:x["intrinsic_table"].update(dictionary_bytes=0),
                lambda x:x["store_profiles"].update(base=True),
                lambda x:x["threshold"]["conditional"].update(spikes=0)):
        wrong=copy.deepcopy(d);mut(wrong)
        with pytest.raises(AssertionError):validate_report(wrong,N)


def test_archived_actual_conditional_projection_store_measurement():
    import hashlib,json
    from pathlib import Path
    from evaluation.native_metal_conditional_projection_store import validate_report
    root=Path(__file__).resolve().parents[1]/"evaluation/results"
    expected={
        "circleci_m4pro_conditional_projection_store.json":"8c64106858a4ca46ba8ba51095c92a731f05080a731a9bfabb36974b775a53f0",
        "circleci_m4pro_conditional_projection_store_manifest.json":"e60bea18a0bd5a778908233f405c9beb23b0a3bbbba40353bd6706bcb026314a"}
    for name,digest in expected.items():assert hashlib.sha256((root/name).read_bytes()).hexdigest()==digest
    d=json.loads((root/"circleci_m4pro_conditional_projection_store.json").read_text())
    validate_report(d,N)
    assert not d["selection"]["qualified"] and d["selection"]["selected"]=="base"
    m=json.loads((root/"circleci_m4pro_conditional_projection_store_manifest.json").read_text())
    assert m["source_head"]=="0178006637d7efec48f3d23d71b898e0d1a33543"
    assert m["source_tree"]=="8a429cb61f56a6520719f87402f62b3c6a814e6b"
    assert m["circle_build_num"]=="18" and m["cpu"]=="Apple M4 Pro (Virtual)"
