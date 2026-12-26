"""Bounded full FP32 learning for a larger, explicitly sparser synthetic graph.

Do not remove edges from a real connectome, change the state limit or reduce
precision. Measure matched chunk sizes on the same newly generated graph.
"""
import argparse
import math
import statistics
import time
from dataclasses import replace
from pathlib import Path

import torch
from core.delayed_pair_stdp import MAX_PLASTICITY_ELEMENTS
from core.heterogeneous_adex_circuit import MAX_PENDING_ELEMENTS
from core.learning_execution import prepare_learning_circuit
from evaluation.heterogeneous_learning_benchmark import learning_workload,condition
from evaluation.heterogeneous_learning_scaling import _ref
from evaluation.native_metal_combined_scale import expected_calls
from evaluation.native_metal_streamed_drive import make_chunk,stream_generated
from evaluation.native_metal_gpu_drive import prepare_gpu_base,gpu_chunks
from evaluation.native_metal_tiled_validation import check_tiled_chunks,cpu_sections,assert_exact_sections
from evaluation.native_metal_launch_geometry import sample_orders,paired_selection
from evaluation.native_cuda_learning_scale_benchmark import threshold
from evaluation.native_cuda_scaled_shard import write_report
from evaluation.matched_neural_step_benchmark import _metadata

N=262144
STEPS=512
CHUNKS={"base":128,"long":256}
LONG_STEPS=1024
LONG_CHUNKS={"base":256,"long":512}
XLONG_STEPS=2048
XLONG_CHUNKS={"base":512,"long":1024}
TILE=64
FANOUT=8
DELAY=4
GIB=1024**3
MIB=1024**2


def horizon_spec(long_horizon=False,*,extra_long_horizon=False):
    if type(long_horizon) is not bool or type(extra_long_horizon) is not bool:raise TypeError("horizon flags must be boolean")
    if long_horizon and extra_long_horizon:raise ValueError("select exactly one horizon")
    if extra_long_horizon:return XLONG_STEPS,XLONG_CHUNKS
    return (LONG_STEPS,LONG_CHUNKS) if long_horizon else (STEPS,CHUNKS)


def benchmark_kind(long_horizon=False,*,extra_long_horizon=False):
    horizon_spec(long_horizon,extra_long_horizon=extra_long_horizon)
    if extra_long_horizon:return "native_metal_large_sparse_extra_long_dictionary_v1"
    return "native_metal_large_sparse_long_v1" if long_horizon else "native_metal_large_sparse_v1"


def dimensions(n,edges_per_neuron=FANOUT):
    if type(n) is not int or n not in (4096,N):
        raise ValueError("unsupported bounded synthetic scale")
    if type(edges_per_neuron) is not int or not 1<=edges_per_neuron<=16:
        raise ValueError("invalid synthetic density")
    edges=n*edges_per_neuron
    state=3*edges+n+DELAY*n
    pending=2*n*DELAY
    return {"neurons":n,"edges":edges,"edges_per_neuron":edges_per_neuron,
            "plasticity_elements":state,"plasticity_limit":MAX_PLASTICITY_ELEMENTS,
            "pending_elements":pending,"pending_limit":MAX_PENDING_ELEMENTS,
            "state_allowed":state<=MAX_PLASTICITY_ELEMENTS and pending<=MAX_PENDING_ELEMENTS}


def planning(n,long_horizon=False,*,extra_long_horizon=False):
    dim=dimensions(n)
    steps,chunks=horizon_spec(long_horizon,extra_long_horizon=extra_long_horizon)
    # Retain the former tiled GPU-generated reserve formulas: two complete
    # native traces, four reference tiles, 256B/edge, 1GiB fixed, three drive
    # copies/basis. Scale prior second static reserve and headroom with n,
    # even though both variants reuse one checked native circuit.
    size=max(chunks.values())
    ledger={"native_trace_reserve":2*n*size*17,"reference_trace_reserve":4*n*TILE*17,
            "edge_reserve":dim["edges"]*256,"fixed_reserve":GIB,
            "bounded_drive_and_basis_reserve":12*n*(size+1)+16*size+1024,
            "second_static_layout_reserve":max(128*MIB,n*2048)}
    if extra_long_horizon:
        ledger["intrinsic_dictionary_and_guard"]=2*(5*40+4*n)
    floor=3*GIB
    estimate=max(floor,sum(ledger.values()))
    extra=max(128*MIB,n*2048)
    return dict(dim,ledger=ledger,floor_bytes=floor,estimate_bytes=estimate,
                extra_headroom_bytes=extra,required_bytes=estimate+extra)


def preflight(n,long_horizon=False,*,extra_long_horizon=False):
    import psutil
    p=planning(n,long_horizon,extra_long_horizon=extra_long_horizon)
    host=int(psutil.virtual_memory().available)
    recommended=int(torch.mps.recommended_max_memory())
    used=int(torch.mps.driver_allocated_memory())
    return dict(p,host_available_bytes=host,mps_recommended_bytes=recommended,
        mps_driver_allocated_bytes=used,allowed=p["state_allowed"] and
        min(host,recommended-used)>=p["required_bytes"])


def create_sparse_workload(n,device):
    dim=dimensions(n)
    if not dim["state_allowed"]:raise ValueError("unchanged state cap")
    cfg,drive,_,budget=learning_workload(n,2,torch.device("cpu"),edges_per_neuron=FANOUT)
    base=drive[1:2].clone();del drive
    g=cfg.connectivity
    assert g.edge_count==dim["edges"] and cfg.max_delay==DELAY
    g=replace(g,pre_indices=g.pre_indices.to(device),post_indices=g.post_indices.to(device),
              weights_nS=g.weights_nS.to(device),is_inhibitory=g.is_inhibitory.to(device))
    cfg,_=condition(replace(cfg,connectivity=g),None,budget,"competitive")
    return cfg,base


def condition_report(n,long_horizon=False,*,extra_long_horizon=False):
    d=dimensions(n)
    steps,chunks=horizon_spec(long_horizon,extra_long_horizon=extra_long_horizon)
    report={"neurons":n,"edges":d["edges"],"edges_per_neuron":FANOUT,
            "steps":steps,"chunks":chunks,"reference_tile":TILE,
            "learning":"competitive","edge_group_size":256}
    if extra_long_horizon:report["compact_neuron_parameters"]=True
    return report


def intrinsic_layout(n):
    return {"original_bytes":40*n,"dictionary_bytes":5*40+4*n,
            "unique_rows":5,"original_table_retained":True}


def verify_intrinsic_layout(c,n):
    table,ids=c._intrinsic_table_tensors
    assert table.shape==(10,5) and ids.shape==(n,)
    assert table.numel()*table.element_size()+ids.numel()*ids.element_size()==5*40+4*n
    return intrinsic_layout(n)


def prepare_dictionary(cfg):
    from evaluation.native_metal_learning_chunk import NativeMetalLearningCircuit
    from evaluation.native_metal_combined_scale import COMMON
    return NativeMetalLearningCircuit(cfg,target_block=True,projection_word=True,
        compact_neuron_parameters=True,edge_group_size=256,**COMMON)


def validate_report(d,n,long_horizon=False,*,extra_long_horizon=False):
    steps,chunks=horizon_spec(long_horizon,extra_long_horizon=extra_long_horizon)
    p=d["preflight"];plan=planning(n,long_horizon,extra_long_horizon=extra_long_horizon)
    assert d["benchmark_kind"]==benchmark_kind(long_horizon,extra_long_horizon=extra_long_horizon) and d["status"]=="complete"
    assert d["environment"]["device_type"]=="mps" and d["environment"]["mps_available"]
    assert d["condition"]==condition_report(n,long_horizon,extra_long_horizon=extra_long_horizon) and p["allowed"] and all(p[k]==v for k,v in plan.items())
    assert min(p["host_available_bytes"],p["mps_recommended_bytes"]-p["mps_driver_allocated_bytes"])>=p["required_bytes"]
    assert d["basis_bytes"]==n*8 and d["native_exact_checkpoint"]=="passed"
    th=d["threshold"]["native"]
    assert th["spikes"]>0 and th["spike_mismatches"]==0 and th["max_abs_voltage_error"]==0 and th["checkpoint"]=="passed"
    if extra_long_horizon:
        assert d["intrinsic_table"]==intrinsic_layout(n)
        assert th["spikes"]=={4096:1820,N:116508}[n]
    for k,c in chunks.items():
        assert d["input_exact"][k]=={"drive_positions":n*steps,"reward_positions":steps,
            "positive":steps//16,"negative":steps//16,"max_generated_drive_bytes":n*c*4}
        a=d["parity"][k]
        assert a["full_checkpoint_parity"]==a["checkpoint_restore_continuation"]=="passed"
        assert a["spike_mismatches"]==0 and a["spikes"]>0 and a["changed_batch_edges"]>0
        assert a["compared_spike_positions"]==n*steps and a["compared_analog_positions"]==4*n*steps
        assert a["native_chunks"]==steps//c and a["reference_tiles"]==steps//TILE
        assert a["max_native_trace_bytes"]==n*c*17 and a["max_reference_trace_bytes"]==n*TILE*17
        assert a["max_simultaneous_trace_bytes"]==n*(c+TILE)*17
        assert d["native_calls"][k]==expected_calls(steps,c,6)
        t=d["timing"][k];v=t["samples_seconds"]
        assert len(v)==5 and all(math.isfinite(x) and x>0 for x in v)
        assert math.isclose(t["median_seconds"],statistics.median(v))
        assert math.isclose(t["steps_s"],steps/statistics.median(v))
        assert math.isclose(t["neuron_steps_s"],n*t["steps_s"])
    a,b=d["parity"]["base"],d["parity"]["long"]
    assert all(a[k]==b[k] for k in ("spikes","changed_batch_edges","compared_spike_positions","compared_analog_positions","checkpoint_tensor_bytes"))
    assert all(set(d[k])==set(chunks) for k in ("parity","input_exact","timing","native_calls"))
    assert d["sample_orders"]==sample_orders(tuple(chunks))
    paired,selection=paired_selection(d["timing"],tuple(chunks))
    assert d["paired"]==paired and d["selection"]==selection


@torch.no_grad()
def run(output,n=N,*,long_horizon=False,extra_long_horizon=False):
    steps,chunks=horizon_spec(long_horizon,extra_long_horizon=extra_long_horizon)
    if not torch.backends.mps.is_available():raise RuntimeError("actual MPS required")
    dev=torch.device("mps")
    report={"benchmark_kind":benchmark_kind(long_horizon,extra_long_horizon=extra_long_horizon),"environment":_metadata(dev),
            "status":"in_progress","condition":condition_report(n,long_horizon,extra_long_horizon=extra_long_horizon),"preflight":preflight(n,long_horizon,extra_long_horizon=extra_long_horizon),
            "limitations":["New synthetic graph with 8 edges/neuron on average; not a pruned or equivalent 16-edge brain circuit.",
                           "No cap relaxation. Same packed planar FP32 edge256 circuit, full native/independent reference trace, only temporal chunk length changes."],
            "parity":{}}
    def publish():write_report(output,report)
    publish()
    if not report["preflight"]["allowed"]:
        report["status"]="blocked_memory";publish();raise RuntimeError("unchanged cap or conservative memory admission refused")
    cfg,base=create_sparse_workload(n,dev);gpu=prepare_gpu_base(base,dev)
    c=prepare_dictionary(cfg) if extra_long_horizon else prepare_learning_circuit(cfg,profile="metal-packed")
    if extra_long_horizon:
        report["intrinsic_table"]=verify_intrinsic_layout(c,n)
        report["limitations"].append("Both compared paths use exact intrinsic parameter dictionary; original full parameter table is retained, lookup bytes are not physical bandwidth.")
    assert c._edge_group_size==256 and not c._vector_output
    report["basis_bytes"]=base.numel()*base.element_size()+gpu.numel()*gpu.element_size()
    report["input_exact"]={}
    for k,chunk in chunks.items():
        count=rewards=pos=neg=0
        for end,current,r in gpu_chunks(gpu,steps,chunk,dev):
            expected,s=make_chunk(base,end-chunk,chunk,dev)
            assert torch.equal(current,expected) and torch.equal(r,s)
            count+=current.numel();rewards+=r.numel()
            pos+=int((r>0).sum());neg+=int((r<0).sum())
            del current,r,expected,s
        assert (count,rewards,pos,neg)==(n*steps,steps,steps//16,steps//16)
        report["input_exact"][k]={"drive_positions":count,"reward_positions":rewards,"positive":pos,"negative":neg,
                                 "max_generated_drive_bytes":n*chunk*4}
    report["threshold"]=threshold(cfg,{"native":c},dev);publish()
    final=None
    for k,chunk in chunks.items():
        p,state=check_tiled_chunks(cfg,gpu_chunks(gpu,steps,chunk,dev),steps,n*steps,TILE,_ref(cfg),c.simulate)
        sections=cpu_sections(state.to_sections(cfg));del state
        if final is None:final=sections
        else:assert_exact_sections(final,sections)
        report["parity"][k]=p;publish()
    del final,sections
    report["native_exact_checkpoint"]="passed"
    calls={k:dict(steps=0,chunks=0,last_dispatches=0) for k in chunks}
    def execute(k):
        start=(c.native_steps,c.native_chunk_calls)
        state=stream_generated(c.simulate,gpu_chunks(gpu,steps,chunks[k],dev));torch.mps.synchronize()
        dc=dict(steps=c.native_steps-start[0],chunks=c.native_chunk_calls-start[1],last_dispatches=c.last_native_dispatches)
        assert dc==expected_calls(steps,chunks[k],1)
        calls[k]["steps"]+=dc["steps"];calls[k]["chunks"]+=dc["chunks"];calls[k]["last_dispatches"]=dc["last_dispatches"]
        del state
    for k in chunks:execute(k)
    orders=sample_orders(tuple(chunks));samples={k:[] for k in chunks}
    for order in orders:
        for k in order:
            torch.mps.synchronize();start=time.perf_counter();execute(k)
            elapsed=time.perf_counter()-start;assert math.isfinite(elapsed) and elapsed>0;samples[k].append(elapsed)
    report["timing"]={k:{"samples_seconds":v,"median_seconds":statistics.median(v),
                          "steps_s":steps/statistics.median(v),"neuron_steps_s":n*steps/statistics.median(v)}
                      for k,v in samples.items()}
    report["sample_orders"]=orders;report["native_calls"]=calls
    report["paired"],report["selection"]=paired_selection(report["timing"],tuple(chunks))
    report["status"]="complete";validate_report(report,n,long_horizon,extra_long_horizon=extra_long_horizon);publish()


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--output",type=Path,required=True)
    p.add_argument("--neurons",type=int,choices=(4096,N),default=N)
    horizons=p.add_mutually_exclusive_group()
    horizons.add_argument("--long-horizon",action="store_true")
    horizons.add_argument("--extra-long-horizon",action="store_true",help="2048 steps, both variants use exact intrinsic dictionary; compares 512 vs 1024 chunks")
    a=p.parse_args()
    if a.output.exists():raise FileExistsError("refuse to overwrite evidence")
    a.output.parent.mkdir(parents=True,exist_ok=True);torch.set_num_threads(2);run(a.output,a.neurons,long_horizon=a.long_horizon,extra_long_horizon=a.extra_long_horizon)

if __name__=="__main__":main()
