import os
import copy
import torch
import pytest

from evaluation.native_metal_learning_chunk import (compress_neuron_parameter_table,compact_neuron_parameter_source,
    NativeMetalLearningCircuit,METAL_SOURCE,single_pass_projection_source,post_factor_source,projection_word_source)
from evaluation.native_metal_large_sparse import create_sparse_workload,N
from evaluation.native_metal_combined_scale import COMMON
from evaluation.native_metal_intrinsic_dictionary import planning_intrinsic,condition_report
from evaluation.native_metal_streamed_drive import make_chunk
from evaluation.native_metal_vector_output import exact_signed
from evaluation.native_metal_tiled_validation import cpu_sections,assert_exact_sections
from evaluation.heterogeneous_learning_benchmark import _check_prepared
from core.learning_execution import prepare_learning_circuit
from core.heterogeneous_adex_circuit import HeterogeneousCircuitState


def test_intrinsic_table_bitwise_roundtrip_signed_zero():
    x=torch.zeros(10,20,dtype=torch.float32)
    x[0,::2]=1.0;x[0,1::2]=-1.0
    x[4,:10]=-0.0
    table,indices=compress_neuron_parameter_table(x)
    assert table.shape==(10,4) and indices.dtype==torch.int32
    back=table.index_select(1,indices.long())
    assert torch.equal(back.view(torch.int32),x.view(torch.int32))
    assert torch.equal(torch.signbit(back),torch.signbit(x))


def test_intrinsic_table_reject_nonfinite_uncompressed_and_invalid_shape():
    a=torch.arange(20,dtype=torch.float32).repeat(10,1)
    with pytest.raises(ValueError):compress_neuron_parameter_table(a)
    with pytest.raises(ValueError):compress_neuron_parameter_table(torch.ones(9,9))
    with pytest.raises(ValueError):compress_neuron_parameter_table(torch.ones(10,20,dtype=torch.float64))
    a=torch.zeros(10,20);a[0,0]=float("nan")
    with pytest.raises(ValueError):compress_neuron_parameter_table(a)


def test_shader_dictionary_changes_only_intrinsic_reads():
    s=projection_word_source(post_factor_source(single_pass_projection_source(METAL_SOURCE)),(18,3))
    x=compact_neuron_parameter_source(s,5)
    assert x[x.index("kernel void emit_project("):]==s[s.index("kernel void emit_project("):]
    assert "params[45+pidx]" in x and "parameter_ids [[buffer(14)]]" in x
    assert "precise::exp(ex)" in x and "float dv=(((-leak*(v-rest)+exponential)-w)+current+total)/cap;" in x
    for bad in (True,0,4097):
        with pytest.raises(ValueError):compact_neuron_parameter_source(s,bad)
    p=planning_intrinsic(N)
    assert p["plasticity_elements"]==7602176 and p["pending_elements"]==2097152
    assert p["ledger"]["intrinsic_dictionary_and_guard"]==2*(5*40+4*N)


def test_actual_mps_intrinsic_dictionary():
    if os.environ.get("CONNECTOME_NATIVE_TEST_DEVICE")!="mps":pytest.skip("actual Metal required")
    if not torch.backends.mps.is_available():pytest.fail("actual MPS unavailable")
    dev=torch.device("mps");cfg,base=create_sparse_workload(4096,dev)
    native=NativeMetalLearningCircuit(cfg,target_block=True,projection_word=True,edge_group_size=256,
        compact_neuron_parameters=True,**COMMON)
    old=prepare_learning_circuit(cfg,profile="metal-packed")
    ref=prepare_learning_circuit(cfg)
    assert native._intrinsic_table_tensors[0].shape==(10,5)
    x,r=make_chunk(base,0,33,dev)
    a=old.simulate(x,modulator=r);b=native.simulate(x,modulator=r)
    exact_signed(cfg,a,b)
    assert_exact_sections(cpu_sections(a.final_state.to_sections(cfg)),cpu_sections(b.final_state.to_sections(cfg)))
    _check_prepared(ref.simulate(x,modulator=r),b,cfg)
    start=old.simulate(x[:9],modulator=r[:9])
    restored=HeterogeneousCircuitState.from_sections(start.final_state.to_sections(cfg),cfg,expected_logical_step=9)
    ca=old.simulate(x[9:],initial_state=restored,modulator=r[9:])
    cb=native.simulate(x[9:],initial_state=restored,modulator=r[9:])
    exact_signed(cfg,ca,cb)
    assert_exact_sections(cpu_sections(ca.final_state.to_sections(cfg)),cpu_sections(cb.final_state.to_sections(cfg)))
    table,ids=native._intrinsic_table_tensors
    save=ids.clone()
    try:
        ids[0]=5
        with pytest.raises(ValueError,match="layout corrupted"):
            native.simulate(x[:1],modulator=r[:1])
    finally:ids.copy_(save)
    save=table.clone()
    try:
        table[0,0]+=1
        with pytest.raises(ValueError,match="layout corrupted"):
            native.simulate(x[:1],modulator=r[:1])
    finally:table.copy_(save)


def test_archived_actual_group_parallel_measurement():
    import hashlib
    import json
    from pathlib import Path
    from evaluation.native_metal_group_parallel_projection import validate_report
    root=Path(__file__).resolve().parents[1]/"evaluation/results"
    for name,sha in {
        "circleci_m4pro_group_parallel.json":"1cf64da9a3044d0262d27b78373cf5129c2e83a7bef32abd3dd794e36610605d",
        "circleci_m4pro_group_parallel_manifest.json":"ac1dcd21913cb69a9f29e43449fd09d394c47f70b9763e5fbc41952d6b9d9b75",
    }.items():assert hashlib.sha256((root/name).read_bytes()).hexdigest()==sha
    report=json.loads((root/"circleci_m4pro_group_parallel.json").read_text())
    validate_report(report,N)
    assert report["selection"]["selected"]=="base" and not report["selection"]["qualified"]
    d=json.loads((root/"circleci_m4pro_group_parallel_manifest.json").read_text())
    assert d["source_head"]=="58a8f864d83029bc8ae1fec852039bd8e71afcd1"
    assert d["source_tree"]=="ed8821ca3c5ed9ec86928f2784da8a743ebaf6b1" and d["circle_build_num"]=="15"


def test_dictionary_report_schema_preserves_full_reference():
    from evaluation.native_metal_intrinsic_dictionary import validate_report,STEPS,CHUNK
    from evaluation.native_metal_combined_scale import expected_calls
    from evaluation.native_metal_launch_geometry import paired_selection,sample_orders
    # Synthetic validator fixture only; not speed evidence.
    plan=planning_intrinsic(N)
    d={"benchmark_kind":"native_metal_intrinsic_dictionary_v1","status":"complete",
       "environment":{"device_type":"mps","mps_available":True},"condition":condition_report(N),
       "geometry":[128,256],"intrinsic_table":{"original_bytes":40*N,"dictionary_bytes":5*40+4*N,"unique_rows":5,"original_table_retained":True},
       "preflight":dict(plan,allowed=True,host_available_bytes=plan["required_bytes"],
                        mps_recommended_bytes=plan["required_bytes"],mps_driver_allocated_bytes=0),
       "input_exact":{"drive_positions":N*STEPS,"reward_positions":STEPS,"positive":64,"negative":64},
       "exact_native":{},"timing":{},"native_calls":{},"independent_parity":{},"threshold":{},
       "native_exact_checkpoint":"passed","sample_orders":sample_orders(("base","dictionary"))}
    for k,seconds in (("base",1.0),("dictionary",.9)):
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
    d["paired"],d["selection"]=paired_selection(d["timing"],("base","dictionary"))
    validate_report(d,N)
    for mut in (lambda x:x["independent_parity"]["dictionary"].update(compared_analog_positions=0),
                lambda x:x["exact_native"]["dictionary"].update(checkpoint="failed"),
                lambda x:x["intrinsic_table"].update(dictionary_bytes=0),
                lambda x:x["threshold"]["dictionary"].update(spikes=0)):
        wrong=copy.deepcopy(d);mut(wrong)
        with pytest.raises(AssertionError):validate_report(wrong,N)


def test_archived_actual_intrinsic_dictionary_measurement():
    import hashlib,json
    from pathlib import Path
    from evaluation.native_metal_intrinsic_dictionary import validate_report
    root=Path(__file__).resolve().parents[1]/"evaluation/results"
    expected={
        "circleci_m4pro_intrinsic_dictionary.json":"dc1729eb249bf1939baee73df490ea62349e043e78428d92c8a35939e49ca09e",
        "circleci_m4pro_intrinsic_dictionary_manifest.json":"fc8a4e1f85887074f8a6a5130c86d56d2eeea2c387de1bfe8a46e68baf6b6a91"}
    for name,digest in expected.items():assert hashlib.sha256((root/name).read_bytes()).hexdigest()==digest
    d=json.loads((root/"circleci_m4pro_intrinsic_dictionary.json").read_text())
    validate_report(d,N)
    assert d["selection"]["qualified"] and d["selection"]["selected"]=="dictionary"
    m=json.loads((root/"circleci_m4pro_intrinsic_dictionary_manifest.json").read_text())
    assert m["source_head"]=="0ccac310a088d87abef950fa525f87af8341e193"
    assert m["source_tree"]=="406418fd37187e42294a8333e97f32e07b753a3f"
    assert m["circle_build_num"]=="16" and m["cpu"]=="Apple M4 Pro (Virtual)"
