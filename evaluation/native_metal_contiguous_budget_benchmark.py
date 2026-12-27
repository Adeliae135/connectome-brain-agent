"""Matched 65K full learning: exact target-major budget rows vs indexed traversal."""
import argparse
import math
import statistics
import time
from pathlib import Path

import torch
from evaluation.native_metal_learning_chunk import NativeMetalLearningCircuit
from evaluation.native_metal_contiguous_budget import NativeMetalContiguousBudgetCircuit
from evaluation.native_metal_vector_output import exact_signed
from evaluation.native_metal_launch_geometry import paired_selection,sample_orders
from evaluation.native_metal_large_sparse import intrinsic_layout
from evaluation.native_metal_tiled_horizon import planning_tiled,preflight_tiled
from evaluation.heterogeneous_learning_benchmark import condition
from evaluation.native_metal_combined_scale import COMMON,expected_calls
from evaluation.native_metal_streamed_drive import create_streamed_workload,make_chunk,stream_generated
from evaluation.native_metal_gpu_drive import prepare_gpu_base,gpu_chunks
from evaluation.native_metal_tiled_validation import check_tiled_chunks,cpu_sections,assert_exact_sections
from evaluation.heterogeneous_learning_scaling import _ref
from evaluation.native_cuda_learning_scale_benchmark import threshold
from evaluation.native_cuda_scaled_shard import write_report
from evaluation.matched_neural_step_benchmark import _metadata

N=65536
STEPS=512
CHUNK=256
TILE=64
NAMES=("base","contiguous")

def condition_report(n):
    if type(n) is not int or n not in (4096,N):raise ValueError("unsupported contiguous budget scale")
    return {"neurons":n,"edges":n*16,"edges_per_neuron":16,"steps":STEPS,"chunk":CHUNK,"reference_tile":TILE,"learning":"competitive"}

def planning_contiguous_budget(n):
    p=planning_tiled(n,STEPS,(CHUNK,CHUNK),TILE)
    # Five synthetic unique ten-field FP32 parameter vectors; one int32 ID per target.
    # Both circuits keep original full table; reserve both compact tables and exact guards.
    extra=4*(5*40+4*n)
    # Retain the int32 CPU row copy and reserve two int32-size chunks
    # for arange and element-wise comparison temporaries.
    ledger=dict(p["ledger"],two_intrinsic_dictionaries_and_guards=extra,second_static_layout_reserve=max(128*1024**2,n*2048),identity_row_cpu_proof_reserve=n*16*4+65536*8)
    estimate=max(p["floor_bytes"],sum(ledger.values()))
    return dict(p,ledger=ledger,estimate_bytes=estimate,required_bytes=estimate+p["extra_headroom_bytes"])


def preflight_contiguous_budget(n):
    p=preflight_tiled(n,STEPS,(CHUNK,CHUNK),TILE)
    p.update(planning_contiguous_budget(n))
    p["allowed"]=p["state_allowed"] and min(p["host_available_bytes"],
        p["mps_recommended_bytes"]-p["mps_driver_allocated_bytes"])>=p["required_bytes"]
    return p


def validate_report(d,n):
    if not __debug__:raise RuntimeError("benchmark validation requires normal Python assertions")
    assert d["benchmark_kind"]=="native_metal_contiguous_budget_v1" and d["status"]=="complete"
    assert d["environment"]["device_type"]=="mps" and d["environment"]["mps_available"]
    assert d["condition"]==condition_report(n) and d["geometry"]==[128,256]
    assert d["logical_avoided_row_bytes_per_budget_first_pass"]==n*16*4
    assert d["budget_row_profiles"]=={"base":False,"contiguous":True}
    assert d["intrinsic_table"]=={"original_bytes":40*n,"dictionary_bytes":5*40+4*n,"unique_rows":5,"original_table_retained":True}
    p=d["preflight"];assert p["allowed"] and all(p[k]==v for k,v in planning_contiguous_budget(n).items())
    assert min(p["host_available_bytes"],p["mps_recommended_bytes"]-p["mps_driver_allocated_bytes"])>=p["required_bytes"]
    assert d["input_exact"]=={"drive_positions":n*STEPS,"reward_positions":STEPS,"positive":32,"negative":32}
    for field in ("exact_native","timing","native_calls","independent_parity","threshold"):
        assert set(d[field])==set(NAMES)
    for k in NAMES:
        p=d["exact_native"][k]
        assert p["full_outputs"]==p["checkpoint"]=="passed" and p["spike_positions"]==n*STEPS and p["analog_positions"]==4*n*STEPS
        assert p["native_calls"]==expected_calls(STEPS,CHUNK,1)
        t=d["timing"][k];v=t["samples_seconds"]
        assert len(v)==5 and all(math.isfinite(x) and x>0 for x in v)
        assert math.isclose(t["median_seconds"],statistics.median(v)) and math.isclose(t["steps_s"],STEPS/statistics.median(v))
        assert math.isclose(t["neuron_steps_s"],n*t["steps_s"])
        assert d["native_calls"][k]==expected_calls(STEPS,CHUNK,6)
        p=d["independent_parity"][k]
        assert p["full_checkpoint_parity"]==p["checkpoint_restore_continuation"]=="passed"
        assert p["spike_mismatches"]==0 and p["spikes"]>0 and p["changed_batch_edges"]>0
        assert p["compared_spike_positions"]==n*STEPS and p["compared_analog_positions"]==4*n*STEPS
        assert p["native_chunks"]==2 and p["reference_tiles"]==8
        assert p["max_native_trace_bytes"]==n*CHUNK*17 and p["max_reference_trace_bytes"]==n*TILE*17
        assert p["max_simultaneous_trace_bytes"]==n*(CHUNK+TILE)*17
        th=d["threshold"][k]
        assert th["spikes"]=={4096:1820,N:29126}[n] and th["spike_mismatches"]==0
        assert th["max_abs_voltage_error"]==0 and th["checkpoint"]=="passed"
    assert d["sample_orders"]==sample_orders(NAMES)
    pairs,selection=paired_selection(d["timing"],NAMES)
    assert d["paired"]==pairs and d["selection"]==selection
    a,b=(d["independent_parity"][k] for k in NAMES)
    assert all(a[k]==b[k] for k in ("spikes","changed_batch_edges","compared_spike_positions","compared_analog_positions","checkpoint_tensor_bytes"))
    assert d["native_exact_checkpoint"]=="passed"

@torch.no_grad()
def run(output,n=N):
    if not __debug__:raise RuntimeError("benchmark requires normal Python assertions")
    cond=condition_report(n)
    if not torch.backends.mps.is_available():raise RuntimeError("actual MPS required")
    dev=torch.device("mps")
    report={"benchmark_kind":"native_metal_contiguous_budget_v1","environment":_metadata(dev),"status":"in_progress",
            "condition":cond,"geometry":[128,256],"budget_row_profiles":{"base":False,"contiguous":True},"intrinsic_table":{"original_bytes":40*n,"dictionary_bytes":5*40+4*n,"unique_rows":5,"original_table_retained":True},
            "limitations":["Both paths use exact intrinsic parameters and identical budget arithmetic; candidate proves rows[j]==j, retains private row tensor/guard and all shader bounds/target checks.",
                           "Original full intrinsic table and budget row map retained. Logical avoided row loads are not physical bandwidth. Synthetic degree16, no biological equivalence."],
            "exact_native":{}}
    def publish():write_report(output,report)
    report["logical_avoided_row_bytes_per_budget_first_pass"]=n*16*4
    report["preflight"]=preflight_contiguous_budget(n);publish()
    if not report["preflight"]["allowed"]:
        report["status"]="blocked_memory";publish();raise RuntimeError("unchanged full learning memory admission refused")
    cfg,base,budget=create_streamed_workload(n,dev);cfg,_=condition(cfg,None,budget,"competitive")
    gpu=prepare_gpu_base(base,dev)
    # The existing packed-long plan already reserves a second static layout.
    circuits={"base":NativeMetalLearningCircuit(cfg,target_block=True,projection_word=True,
        compact_neuron_parameters=True,edge_group_size=256,**COMMON),
        "contiguous":NativeMetalContiguousBudgetCircuit(cfg)}

    for k,c in circuits.items():
        assert getattr(c,"_contiguous_budget_rows",False)==(k=="contiguous")
        table,ids=c._intrinsic_table_tensors
        assert table.shape==(10,5) and ids.shape==(n,)
        assert table.numel()*table.element_size()+ids.numel()*ids.element_size()==5*40+4*n
    assert torch.equal(circuits["base"]._intrinsic_table_tensors[0],circuits["contiguous"]._intrinsic_table_tensors[0])
    assert torch.equal(circuits["base"]._intrinsic_table_tensors[1],circuits["contiguous"]._intrinsic_table_tensors[1])
    counts={k:dict(steps=0,chunks=0,last_dispatches=0) for k in NAMES}
    def execute_chunk(k,current,signal,state):
        c=circuits[k];start=(c.native_steps,c.native_chunk_calls)
        trace=c.simulate(current,initial_state=state,modulator=signal)
        for field in ("voltage_mV","adaptation_pA","excitatory_current_pA","inhibitory_current_pA"):
            value=getattr(trace,field)
            assert value.shape==(CHUNK,1,n) and value.stride(-1)==1
        counts[k]["steps"]+=c.native_steps-start[0];counts[k]["chunks"]+=c.native_chunk_calls-start[1]
        counts[k]["last_dispatches"]=c.last_native_dispatches
        return trace
    state=None;count=reward_count=pos=neg=0
    for end,current,signal in gpu_chunks(gpu,STEPS,CHUNK,dev):
        expected,reward=make_chunk(base,end-CHUNK,CHUNK,dev)
        assert torch.equal(current,expected) and torch.equal(signal,reward)
        count+=current.numel();reward_count+=signal.numel()
        pos+=int((signal>0).sum());neg+=int((signal<0).sum());del expected,reward
        before=cpu_sections(state.to_sections(cfg)) if state is not None else None
        a=execute_chunk("base",current,signal,state)
        b=execute_chunk("contiguous",current,signal,state)
        exact_signed(cfg,a,b)
        assert_exact_sections(cpu_sections(a.final_state.to_sections(cfg)),cpu_sections(b.final_state.to_sections(cfg)))
        if before is not None:assert_exact_sections(before,cpu_sections(state.to_sections(cfg)))
        state=a.final_state
        del a,b,current,signal,before
    del state
    assert (count,reward_count,pos,neg)==(n*STEPS,STEPS,32,32)
    report["input_exact"]={"drive_positions":count,"reward_positions":reward_count,"positive":pos,"negative":neg}
    for k,v in counts.items():
        assert v==expected_calls(STEPS,CHUNK,1)
        report["exact_native"][k]={"full_outputs":"passed","checkpoint":"passed","spike_positions":count,"analog_positions":4*count,"native_calls":v}
    publish()
    calls={k:dict(steps=0,chunks=0,last_dispatches=0) for k in NAMES}
    def execute(k):
        c=circuits[k];start=(c.native_steps,c.native_chunk_calls)
        result=stream_generated(c.simulate,gpu_chunks(gpu,STEPS,CHUNK,dev));torch.mps.synchronize()
        delta={"steps":c.native_steps-start[0],"chunks":c.native_chunk_calls-start[1],"last_dispatches":c.last_native_dispatches}
        assert delta==expected_calls(STEPS,CHUNK,1)
        calls[k]["steps"]+=delta["steps"];calls[k]["chunks"]+=delta["chunks"];calls[k]["last_dispatches"]=delta["last_dispatches"]
        del result
    for k in NAMES:execute(k)
    orders=sample_orders(NAMES);samples={k:[] for k in NAMES}
    for order in orders:
        for k in order:
            torch.mps.synchronize();start=time.perf_counter();execute(k)
            elapsed=time.perf_counter()-start;assert math.isfinite(elapsed) and elapsed>0;samples[k].append(elapsed)
    report["timing"]={k:{"samples_seconds":v,"median_seconds":statistics.median(v),
       "steps_s":STEPS/statistics.median(v),"neuron_steps_s":n*STEPS/statistics.median(v)} for k,v in samples.items()}
    report["sample_orders"]=orders;report["native_calls"]=calls
    report["paired"],report["selection"]=paired_selection(report["timing"],NAMES);publish()
    report["independent_parity"]={};report["threshold"]={};final=None
    for k,c in circuits.items():
        report["threshold"][k]=threshold(cfg,{"native":c},dev)["native"]
        parity,state=check_tiled_chunks(cfg,gpu_chunks(gpu,STEPS,CHUNK,dev),STEPS,n*STEPS,TILE,_ref(cfg),c.simulate,lambda:None)
        sections=cpu_sections(state.to_sections(cfg));del state
        if final is None:final=sections
        else:assert_exact_sections(final,sections)
        report["independent_parity"][k]=parity;publish()
    report["native_exact_checkpoint"]="passed";report["status"]="complete"
    validate_report(report,n);publish()

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output",type=Path,required=True);p.add_argument("--neurons",type=int,choices=(4096,N),default=N)
    args=p.parse_args()
    if args.output.exists():raise FileExistsError("refuse to overwrite evidence")
    args.output.parent.mkdir(parents=True,exist_ok=True);torch.set_num_threads(2);run(args.output,args.neurons)
if __name__=="__main__":main()
