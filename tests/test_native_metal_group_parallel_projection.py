import copy
import hashlib
import json
import os
from pathlib import Path
import pytest
import torch
from evaluation.native_metal_learning_chunk import (pack_projection_group_ends,group_parallel_projection_source,
    METAL_SOURCE,single_pass_projection_source,projection_word_source,NativeMetalLearningCircuit)
from evaluation.native_metal_combined_scale import COMMON
from evaluation.native_metal_large_sparse import create_sparse_workload,N
from evaluation.native_metal_group_parallel_projection import planning_group,condition_report
from evaluation.native_metal_streamed_drive import make_chunk
from evaluation.native_metal_vector_output import exact_signed
from evaluation.heterogeneous_learning_benchmark import _check_prepared
from evaluation.native_metal_tiled_validation import cpu_sections,assert_exact_sections
from core.learning_execution import prepare_learning_circuit
from core.heterogeneous_adex_circuit import HeterogeneousCircuitState,SECTION


def mixed_layout():
    # target0 two groups (0,7); target1 empty; target2 all four entries in
    # one group; target3 one member. Packed target-local row and source.
    n=4;sb=2;gb=3
    degree=torch.tensor([2,0,4,1],dtype=torch.int32)
    ptr=torch.tensor([0,128],dtype=torch.int32)
    target_ptr=torch.tensor([0,2,2,6,7],dtype=torch.int32)
    key=torch.zeros(128,dtype=torch.int32)
    for i,groups in ((0,(0,7)),(2,(2,2,2,2)),(3,(6,))):
        for r,g in enumerate(groups):
            key[r*32+i]=((r+i)%n)|(g<<sb)|(r<<(sb+gb))
    present=torch.tensor([1,0,1,0,0,0,1,1],dtype=torch.uint8)
    return ptr,degree,key,target_ptr,present,n,4,7,(sb,gb)


def test_group_partitions_empty_rows_and_gaps():
    args=mixed_layout();words=pack_projection_group_ends(*args)
    assert words.shape==(2,4) and words.dtype==torch.int32
    ends=torch.stack(tuple((words[g//4].long()>>(8*(g%4)))&255 for g in range(8)),dim=1)
    assert ends.tolist()==[[1,1,1,1,1,1,1,2],[0]*8,[0,0,4,4,4,4,4,4],[0,0,0,0,0,0,1,1]]


@pytest.mark.parametrize("mutation",["group_order","absent_group","row_offset","short_ptr","degree_overflow","wrong_depth","negative_key"])
def test_invalid_group_metadata(mutation):
    args=list(mixed_layout())
    if mutation=="group_order":
        args[2][0]=(7<<2);args[2][32]=(1<<5)
    if mutation=="absent_group":args[4][7]=0
    if mutation=="row_offset":args[2][0]=7<<5
    if mutation=="short_ptr":args[0][-1]=32
    if mutation=="degree_overflow":args[1][0]=256
    if mutation=="wrong_depth":args[6]=3
    if mutation=="negative_key":args[2][0]=-1
    with pytest.raises(ValueError):pack_projection_group_ends(*args)


def test_shader_scope_and_memory():
    s=projection_word_source(single_pass_projection_source(METAL_SOURCE),(2,3))
    x=group_parallel_projection_source(s,(2,3))
    assert x[:x.index("kernel void emit_project(")]==s[:s.index("kernel void emit_project(")]
    assert x[x.index("inline float clip_local"):]==s[s.index("inline float clip_local"):]
    assert "device atomic_int* ok" in x and "ring[pos]=next" in x and "sum=sum+weights[row_base+offset]" in x
    assert "SOURCE_BITS" not in x and "OFFSET_SHIFT" not in x
    assert condition_report(N)["edges"]==2097152
    p=planning_group(N)
    assert p["plasticity_elements"]==7602176 and p["pending_elements"]==2097152
    assert p["ledger"]["projection_group_metadata_and_guard"]==16*N
    assert p["required_bytes"]>=10002375680


def test_archived_actual_stage_measurement():
    from evaluation.native_metal_large_stage_profile import validate_report
    root=Path(__file__).resolve().parents[1]/"evaluation/results"
    for f,sha in {
        "circleci_m4pro_large_stage.json":"86820619e83af086b5ca470758b95c506fe2dbb47e68da77fb2150cb810615ed",
        "circleci_m4pro_large_stage_manifest.json":"8110db3d713cbbf5519415b2dd945d054ba9ab7fccf62c3142e973045158e035",
    }.items():assert hashlib.sha256((root/f).read_bytes()).hexdigest()==sha
    validate_report(json.loads((root/"circleci_m4pro_large_stage.json").read_text()))
    d=json.loads((root/"circleci_m4pro_large_stage_manifest.json").read_text())
    assert d["source_head"]=="d260ce97795514438003fea0c9ed15ddad6918b0"
    assert d["source_tree"]=="ad30f9d6fda897a2061548601c2feef572f39d74" and d["circle_build_num"]=="14"


def test_actual_mps_group_projection():
    if os.environ.get("CONNECTOME_NATIVE_TEST_DEVICE")!="mps":pytest.skip("actual Metal required")
    if not torch.backends.mps.is_available():pytest.fail("actual MPS unavailable")
    dev=torch.device("mps");cfg,base=create_sparse_workload(4096,dev)
    native=NativeMetalLearningCircuit(cfg,target_block=True,projection_word=True,edge_group_size=256,
        group_parallel_projection=True,**COMMON)
    old=prepare_learning_circuit(cfg,profile="metal-packed")
    ref=prepare_learning_circuit(cfg)
    x,r=make_chunk(base,0,33,dev)
    a=old.simulate(x,modulator=r);b=native.simulate(x,modulator=r)
    exact_signed(cfg,a,b)
    assert_exact_sections(cpu_sections(a.final_state.to_sections(cfg)),cpu_sections(b.final_state.to_sections(cfg)))
    _check_prepared(ref.simulate(x,modulator=r),b,cfg)
    start=old.simulate(x[:9],modulator=r[:9])
    sections=start.final_state.to_sections(cfg)
    for key in ("pending_excitatory_nS","pending_inhibitory_nS"):
        q=sections[SECTION][key];zeros=q==0
        assert bool(zeros.any());q[zeros]=-0.0
        assert bool(torch.signbit(q[zeros]).all())
    restored=HeterogeneousCircuitState.from_sections(sections,cfg,expected_logical_step=9)
    # Signed-zero pending ring entries must be canonicalized by the same
    # original +0 additions; exact all-section check catches any difference.
    ca=old.simulate(x[9:],initial_state=restored,modulator=r[9:])
    cb=native.simulate(x[9:],initial_state=restored,modulator=r[9:])
    exact_signed(cfg,ca,cb)
    assert_exact_sections(cpu_sections(ca.final_state.to_sections(cfg)),cpu_sections(cb.final_state.to_sections(cfg)))
    words,=native._projection_group_tensors
    saved=words.clone()
    try:
        words[0,0]^=1
        with pytest.raises(ValueError,match="layout corrupted"):
            native.simulate(x[:1],modulator=r[:1])
    finally:words.copy_(saved)


def test_group_report_schema_preserves_full_reference():
    from evaluation.native_metal_group_parallel_projection import validate_report,STEPS,CHUNK
    from evaluation.native_metal_combined_scale import expected_calls
    from evaluation.native_metal_launch_geometry import paired_selection,sample_orders
    # Synthetic validator fixture only; not speed evidence.
    plan=planning_group(N)
    d={"benchmark_kind":"native_metal_group_parallel_projection_v1","status":"complete",
       "environment":{"device_type":"mps","mps_available":True},"condition":condition_report(N),
       "geometry":[128,256],"projection_threads":{"base":N,"group":8*N},"group_metadata_bytes":8*N,
       "preflight":dict(plan,allowed=True,host_available_bytes=plan["required_bytes"],
                        mps_recommended_bytes=plan["required_bytes"],mps_driver_allocated_bytes=0),
       "input_exact":{"drive_positions":N*STEPS,"reward_positions":STEPS,"positive":64,"negative":64},
       "exact_native":{},"timing":{},"native_calls":{},"independent_parity":{},"threshold":{},
       "native_exact_checkpoint":"passed","sample_orders":sample_orders(("base","group"))}
    for k,seconds in (("base",1.0),("group",.9)):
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
    d["paired"],d["selection"]=paired_selection(d["timing"],("base","group"))
    validate_report(d,N)
    for mut in (lambda x:x["independent_parity"]["group"].update(compared_analog_positions=0),
                lambda x:x["exact_native"]["group"].update(checkpoint="failed"),
                lambda x:x.update(group_metadata_bytes=0),
                lambda x:x["threshold"]["group"].update(spikes=0)):
        wrong=copy.deepcopy(d);mut(wrong)
        with pytest.raises(AssertionError):validate_report(wrong,N)
