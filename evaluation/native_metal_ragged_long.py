"""Matched 2560-step dictionary learning: 1024/1024/512 vs 1280/1280 chunks."""
import argparse
import math
import statistics
import time
from pathlib import Path

import torch
from evaluation.native_metal_large_sparse import (
    N,TILE,planning,create_sparse_workload,prepare_dictionary,verify_intrinsic_layout,intrinsic_layout,
)
from evaluation.native_metal_launch_geometry import sample_orders,paired_selection
from evaluation.native_metal_streamed_drive import make_chunk,stream_generated
from evaluation.native_metal_gpu_drive import prepare_gpu_base,gpu_chunks
from evaluation.native_metal_tiled_validation import check_tiled_chunks,cpu_sections,assert_exact_sections
from evaluation.heterogeneous_learning_scaling import _ref
from evaluation.native_cuda_learning_scale_benchmark import threshold
from evaluation.native_cuda_scaled_shard import write_report
from evaluation.matched_neural_step_benchmark import _metadata

STEPS=2560
CHUNKS={"base":1024,"long":1280}
KIND="native_metal_ragged_long_dictionary_v1"


def chunk_lengths(chunk):
    if type(chunk) is not int or chunk not in CHUNKS.values():
        raise ValueError("unsupported ragged chunk")
    return tuple(min(chunk,STEPS-start) for start in range(0,STEPS,chunk))


def condition_report(n):
    p=planning(n,extra_long_horizon=True)
    return {"neurons":n,"edges":p["edges"],"edges_per_neuron":8,"steps":STEPS,
            "chunks":dict(CHUNKS),"chunk_lengths":{k:list(chunk_lengths(c)) for k,c in CHUNKS.items()},
            "reference_tile":TILE,"learning":"competitive","edge_group_size":256,"compact_neuron_parameters":True}


def planning_ragged(n):
    # Keep the prior conservative admission and grow its full native trace
    # and generated drive reserves. No relaxation of any other reserve/cap.
    p=planning(n,extra_long_horizon=True)
    size=max(CHUNKS.values())
    ledger=dict(p["ledger"],native_trace_reserve=2*n*size*17,
                bounded_drive_and_basis_reserve=12*n*(size+1)+16*size+1024)
    assert all(ledger[k]>=v for k,v in p["ledger"].items())
    estimate=max(p["floor_bytes"],sum(ledger.values()))
    return dict(p,ledger=ledger,estimate_bytes=estimate,required_bytes=estimate+p["extra_headroom_bytes"])


def preflight_ragged(n):
    import psutil
    p=planning_ragged(n)
    host=int(psutil.virtual_memory().available)
    recommended=int(torch.mps.recommended_max_memory())
    used=int(torch.mps.driver_allocated_memory())
    return dict(p,host_available_bytes=host,mps_recommended_bytes=recommended,
                mps_driver_allocated_bytes=used,allowed=p["state_allowed"] and
                min(host,recommended-used)>=p["required_bytes"])


def ragged_calls(chunk,runs):
    lengths=chunk_lengths(chunk)
    tail=lengths[-1]
    assert all(v%64==0 for v in lengths) and sum(lengths)==STEPS
    return {"steps":STEPS*runs,"chunks":len(lengths)*runs,
            "last_dispatches":3*tail+tail//8+1}


def validate_report(d,n):
    assert d["benchmark_kind"]==KIND and d["status"]=="complete"
    assert d["environment"]["device_type"]=="mps" and d["environment"]["mps_available"]
    assert d["condition"]==condition_report(n) and d["intrinsic_table"]==intrinsic_layout(n)
    p=d["preflight"];assert p["allowed"] and all(p[k]==v for k,v in planning_ragged(n).items())
    assert min(p["host_available_bytes"],p["mps_recommended_bytes"]-p["mps_driver_allocated_bytes"])>=p["required_bytes"]
    assert d["basis_bytes"]==n*8 and d["native_exact_checkpoint"]=="passed"
    th=d["threshold"]["native"]
    assert th["spikes"]=={4096:1820,N:116508}[n] and th["spike_mismatches"]==0
    assert th["max_abs_voltage_error"]==0 and th["checkpoint"]=="passed"
    for k,c in CHUNKS.items():
        assert d["input_exact"][k]=={"drive_positions":n*STEPS,"reward_positions":STEPS,
            "positive":160,"negative":160,"max_generated_drive_bytes":n*c*4}
        a=d["parity"][k]
        assert a["full_checkpoint_parity"]==a["checkpoint_restore_continuation"]=="passed"
        assert a["spike_mismatches"]==0 and a["spikes"]>0 and a["changed_batch_edges"]>0
        assert a["compared_spike_positions"]==n*STEPS and a["compared_analog_positions"]==4*n*STEPS
        assert a["native_chunks"]==len(chunk_lengths(c)) and a["reference_tiles"]==STEPS//TILE
        assert a["max_native_trace_bytes"]==n*c*17 and a["max_reference_trace_bytes"]==n*TILE*17
        assert a["max_simultaneous_trace_bytes"]==n*(c+TILE)*17
        assert d["native_calls"][k]==ragged_calls(c,6)
        t=d["timing"][k];v=t["samples_seconds"]
        assert len(v)==5 and all(math.isfinite(x) and x>0 for x in v)
        assert math.isclose(t["median_seconds"],statistics.median(v))
        assert math.isclose(t["steps_s"],STEPS/statistics.median(v))
        assert math.isclose(t["neuron_steps_s"],n*t["steps_s"])
    a,b=d["parity"]["base"],d["parity"]["long"]
    assert all(a[k]==b[k] for k in ("spikes","changed_batch_edges","compared_spike_positions","compared_analog_positions","checkpoint_tensor_bytes"))
    assert all(set(d[k])==set(CHUNKS) for k in ("parity","input_exact","timing","native_calls"))
    assert d["sample_orders"]==sample_orders(tuple(CHUNKS))
    paired,selection=paired_selection(d["timing"],tuple(CHUNKS))
    assert d["paired"]==paired and d["selection"]==selection


@torch.no_grad()
def run(output,n=N):
    if not torch.backends.mps.is_available():raise RuntimeError("actual MPS required")
    dev=torch.device("mps")
    report={"benchmark_kind":KIND,"environment":_metadata(dev),"status":"in_progress",
            "condition":condition_report(n),"preflight":preflight_ragged(n),"parity":{},
            "limitations":["Same synthetic degree8 FP32 competitive circuit; both use exact intrinsic dictionary, scalar edge256.",
                "Matched 2560-step horizon, baseline tail is a full 512-step chunk; candidate 1280 twice.",
                "Full independent tiled analog/spike validation and exact final checkpoint; no cap relaxation or default change."]}
    def publish():write_report(output,report)
    publish()
    if not report["preflight"]["allowed"]:
        report["status"]="blocked_memory";publish();raise RuntimeError("unchanged cap or conservative memory admission refused")
    cfg,base=create_sparse_workload(n,dev);gpu=prepare_gpu_base(base,dev)
    c=prepare_dictionary(cfg)
    report["intrinsic_table"]=verify_intrinsic_layout(c,n)
    assert c._edge_group_size==256 and not c._vector_output
    report["basis_bytes"]=base.numel()*base.element_size()+gpu.numel()*gpu.element_size()
    report["input_exact"]={}
    for k,chunk in CHUNKS.items():
        count=rewards=pos=neg=0;lengths=[];peak=0
        for end,current,r in gpu_chunks(gpu,STEPS,chunk,dev):
            length=current.shape[0];lengths.append(length);peak=max(peak,current.numel()*4)
            expected,s=make_chunk(base,end-length,length,dev)
            assert torch.equal(current,expected) and torch.equal(r,s)
            count+=current.numel();rewards+=r.numel()
            pos+=int((r>0).sum());neg+=int((r<0).sum())
            del current,r,expected,s
        assert tuple(lengths)==chunk_lengths(chunk)
        assert (count,rewards,pos,neg)==(n*STEPS,STEPS,160,160)
        report["input_exact"][k]={"drive_positions":count,"reward_positions":rewards,"positive":pos,"negative":neg,
                                 "max_generated_drive_bytes":peak}
    report["threshold"]=threshold(cfg,{"native":c},dev);publish()
    final=None
    for k,chunk in CHUNKS.items():
        report["current"]={"validation":k};publish()
        p,state=check_tiled_chunks(cfg,gpu_chunks(gpu,STEPS,chunk,dev),STEPS,n*STEPS,TILE,_ref(cfg),c.simulate)
        sections=cpu_sections(state.to_sections(cfg));del state
        if final is None:final=sections
        else:assert_exact_sections(final,sections)
        report["parity"][k]=p;publish()
    del final,sections
    report["native_exact_checkpoint"]="passed"
    calls={k:dict(steps=0,chunks=0,last_dispatches=0) for k in CHUNKS}
    def execute(k):
        start=(c.native_steps,c.native_chunk_calls)
        state=stream_generated(c.simulate,gpu_chunks(gpu,STEPS,CHUNKS[k],dev));torch.mps.synchronize()
        dc=dict(steps=c.native_steps-start[0],chunks=c.native_chunk_calls-start[1],last_dispatches=c.last_native_dispatches)
        assert dc==ragged_calls(CHUNKS[k],1)
        calls[k]["steps"]+=dc["steps"];calls[k]["chunks"]+=dc["chunks"];calls[k]["last_dispatches"]=dc["last_dispatches"]
        del state
    for k in CHUNKS:execute(k)
    orders=sample_orders(tuple(CHUNKS));samples={k:[] for k in CHUNKS}
    for i,order in enumerate(orders):
        report["current"]={"timing_pair":i+1};publish()
        for k in order:
            torch.mps.synchronize();start=time.perf_counter();execute(k)
            elapsed=time.perf_counter()-start;assert math.isfinite(elapsed) and elapsed>0;samples[k].append(elapsed)
    report["timing"]={k:{"samples_seconds":v,"median_seconds":statistics.median(v),
                          "steps_s":STEPS/statistics.median(v),"neuron_steps_s":n*STEPS/statistics.median(v)}
                      for k,v in samples.items()}
    report["sample_orders"]=orders;report["native_calls"]=calls
    report["paired"],report["selection"]=paired_selection(report["timing"],tuple(CHUNKS))
    report.pop("current",None)
    report["status"]="complete";validate_report(report,n);publish()


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--output",type=Path,required=True)
    p.add_argument("--neurons",type=int,choices=(4096,N),default=N);a=p.parse_args()
    if a.output.exists():raise FileExistsError("refuse to overwrite evidence")
    a.output.parent.mkdir(parents=True,exist_ok=True);torch.set_num_threads(2);run(a.output,a.neurons)


if __name__=="__main__":main()
