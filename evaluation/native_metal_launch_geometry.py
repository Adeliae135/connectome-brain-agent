"""Matched Metal launch geometry screen without changing FP32 shader math.

All candidates and control use the same checked proxy and circuit layout.
Screen every candidate against the direct native full traces/checkpoint,
then full independent reference for control and any qualifying winner.
"""
import argparse
import math
import statistics
import time
from pathlib import Path

import torch
from evaluation.native_metal_learning_chunk import NativeMetalLearningCircuit
from evaluation.native_metal_learning_profile import exact
from evaluation.native_metal_packed_long2048 import (
    N, STEPS, TILE, planning_packed_long, preflight_packed_long,
)
from evaluation.native_metal_combined_scale import COMMON,expected_calls
from evaluation.native_metal_projection_word import planning_projection_word,preflight_projection_word
from evaluation.native_metal_streamed_drive import create_streamed_workload,make_chunk,stream_generated
from evaluation.native_metal_gpu_drive import prepare_gpu_base,gpu_chunks
from evaluation.native_metal_tiled_validation import check_tiled_chunks,cpu_sections,assert_exact_sections
from evaluation.heterogeneous_learning_scaling import _ref
from evaluation.heterogeneous_learning_benchmark import condition
from evaluation.native_cuda_learning_scale_benchmark import threshold
from evaluation.native_cuda_scaled_shard import write_report
from evaluation.matched_neural_step_benchmark import _metadata

CHUNK=1024
GEOMETRIES={"base":(128,256),"edge128":(128,128),"edge512":(128,512),
            "neuron64":(64,256),"neuron256":(256,256)}
NEURON_STAGES=frozenset(("integrate_step","emit_project","apply_budget","finish_post_history"))
MIN_GAIN=1.05
MIN_WINS=4
SCALE_GEOMETRIES=("base","edge512")

def screen_spec(n,scale_screen=False):
    """Keep the previous 65K/4K screen; bound the follow-up to two scales."""
    if type(n) is not int:
        raise ValueError("invalid circuit scale")
    if scale_screen:
        if n==4096:return STEPS,CHUNK,SCALE_GEOMETRIES
        if n==131072:return 1024,512,SCALE_GEOMETRIES
    elif n in (4096,N):
        return STEPS,CHUNK,tuple(GEOMETRIES)
    raise ValueError("unsupported geometry condition")

def screen_plan(n,scale_screen=False):
    _,chunk,_=screen_spec(n,scale_screen)
    return planning_projection_word(chunk,n) if n==131072 else planning_packed_long(n)

def screen_preflight(n,scale_screen=False):
    _,chunk,_=screen_spec(n,scale_screen)
    return preflight_projection_word(chunk,n) if n==131072 else preflight_packed_long(n)

def sample_orders(names,count=5):
    names=list(names)
    return [names[i%len(names):]+names[:i%len(names)] for i in range(count)]

def screen_kind(scale_screen):
    return "native_metal_launch_geometry_scale_v1" if scale_screen else "native_metal_launch_geometry_v1"


def group_geometry(name,threads,original,geometry):
    if geometry not in GEOMETRIES:
        raise ValueError("unknown bounded launch geometry")
    if name not in NEURON_STAGES and name!="update_edge":
        raise ValueError("unexpected native kernel")
    if len(threads)!=3 or threads[1:]!=[1,1] or type(threads[0]) is not int or threads[0]<1:
        raise ValueError("unexpected launch grid")
    n=threads[0]
    edge=name=="update_edge"
    default=256 if edge else 128
    if original!=[min(n,default),1,1]:
        raise ValueError("existing launch geometry changed")
    size=GEOMETRIES[geometry][int(edge)]
    return [min(n,size),1,1]

class GeometryLibrary:
    """Opt-in proxy, exact same dispatch and arguments except checked group size."""
    def __init__(self,library,geometry):
        if geometry not in GEOMETRIES:
            raise ValueError("unknown bounded launch geometry")
        self._library=library
        self._geometry=geometry

    def __getattr__(self,name):
        fn=getattr(self._library,name)
        if name not in NEURON_STAGES and name!="update_edge":
            return fn
        def launch(*args,**kwargs):
            kwargs["group_size"]=group_geometry(name,kwargs["threads"],kwargs["group_size"],self._geometry)
            return fn(*args,**kwargs)
        # Cache wrappers; no allocation of a new wrapper per native call.
        setattr(self,name,launch)
        return launch

def paired_selection(timing,names=tuple(GEOMETRIES)):
    base=timing["base"]["samples_seconds"]
    paired={}
    for k in names:
        if k=="base":continue
        values=timing[k]["samples_seconds"]
        ratios=[a/b for a,b in zip(base,values,strict=True)]
        paired[k]={"ratios":ratios,"median_ratio":statistics.median(ratios),
                   "faster_pairs":sum(r>1 for r in ratios),
                   "median_throughput_ratio":timing[k]["steps_s"]/timing["base"]["steps_s"]}
    qualified=[k for k,p in paired.items() if p["faster_pairs"]>=MIN_WINS
               and p["median_ratio"]>=MIN_GAIN and p["median_throughput_ratio"]>=MIN_GAIN]
    selected=max(qualified,key=lambda k:paired[k]["median_ratio"]) if qualified else "base"
    return paired,{"selected":selected,"qualified":bool(qualified),
                   "min_gain":MIN_GAIN,"min_wins":MIN_WINS}

def validate_report(d,n,scale_screen=False):
    steps,chunk,names=screen_spec(n,scale_screen)
    assert d["benchmark_kind"]==screen_kind(scale_screen)
    assert d["status"]=="complete" and d["environment"]["device_type"]=="mps" and d["environment"]["mps_available"]
    assert d["condition"]=={"neurons":n,"edges":n*16,"steps":steps,"chunk":chunk,"reference_tile":TILE,"learning":"competitive"}
    assert d["geometries"]=={k:list(GEOMETRIES[k]) for k in names}
    p=d["preflight"];assert p["allowed"] and all(p[k]==v for k,v in screen_plan(n,scale_screen).items())
    assert min(p["host_available_bytes"],p["mps_recommended_bytes"]-p["mps_driver_allocated_bytes"])>=p["required_bytes"]
    assert d["input_exact"]=={"drive_positions":n*steps,"reward_positions":steps,"positive":steps//16,"negative":steps//16}
    assert set(d["exact_native"])==set(d["timing"])==set(d["native_calls"])==set(names)
    for k in names:
        p=d["exact_native"][k]
        assert p["full_outputs"]==p["checkpoint"]=="passed" and p["spike_positions"]==n*steps and p["analog_positions"]==4*n*steps
        assert p["native_calls"]==expected_calls(steps,chunk,1)
        t=d["timing"][k];assert len(t["samples_seconds"])==5 and all(math.isfinite(x) and x>0 for x in t["samples_seconds"])
        assert math.isclose(t["median_seconds"],statistics.median(t["samples_seconds"]))
        assert math.isclose(t["steps_s"],steps/t["median_seconds"])
        assert math.isclose(t["neuron_steps_s"],n*t["steps_s"])
        assert d["native_calls"][k]==expected_calls(steps,chunk,6)
    assert d["sample_orders"]==sample_orders(names)
    paired,selection=paired_selection(d["timing"],names)
    assert d["paired"]==paired and d["selection"]==selection
    tested=set(names) if scale_screen else {"base",selection["selected"]}
    assert set(d["independent_parity"])==tested and set(d["threshold"])==tested
    for k in tested:
        t=d["threshold"][k]
        assert t["spikes"]>0 and t["spike_mismatches"]==0 and t["max_abs_voltage_error"]==0 and t["checkpoint"]=="passed"
        p=d["independent_parity"][k]
        assert p["full_checkpoint_parity"]==p["checkpoint_restore_continuation"]=="passed"
        assert p["spike_mismatches"]==0 and p["spikes"]>0 and p["changed_batch_edges"]>0
        assert p["compared_spike_positions"]==n*steps and p["compared_analog_positions"]==4*n*steps
        assert p["native_chunks"]==steps//chunk and p["reference_tiles"]==steps//TILE
        assert p["max_native_trace_bytes"]==n*chunk*17
        assert p["max_reference_trace_bytes"]==n*TILE*17
        assert p["max_simultaneous_trace_bytes"]==n*(chunk+TILE)*17
    a=d["independent_parity"]["base"];b=d["independent_parity"]["edge512" if scale_screen else selection["selected"]]
    assert all(a[k]==b[k] for k in ("spikes","changed_batch_edges","compared_spike_positions","compared_analog_positions","checkpoint_tensor_bytes"))
    assert d["threshold"]["base"]["spikes"]==d["threshold"]["edge512" if scale_screen else selection["selected"]]["spikes"]
    if scale_screen:assert all(t["spikes"]=={4096:1820,131072:58252}[n] for t in d["threshold"].values())
    assert d["native_exact_checkpoint"]=="passed"

@torch.no_grad()
def run(output,n=N,scale_screen=False):
    steps,chunk,names=screen_spec(n,scale_screen)
    if not torch.backends.mps.is_available():raise RuntimeError("actual MPS required")
    dev=torch.device("mps")
    report={"benchmark_kind":screen_kind(scale_screen),"environment":_metadata(dev),
            "status":"in_progress","condition":{"neurons":n,"edges":n*16,"steps":steps,"chunk":chunk,"reference_tile":TILE,"learning":"competitive"},
            "geometries":{k:list(GEOMETRIES[k]) for k in names},
            "limitations":["Same shader, FP32 arithmetic, input, topology, and canonical state. Only checked threadgroup size changes.",
              "All timed variants use identical proxy overhead; compare within this run, not directly to prior nonproxy peak.",
              "All geometry routes exact full output against direct native, independent full reference for control and qualifying winner. No production default change."],
            "exact_native":{}}
    if scale_screen:report["limitations"][2]="Both geometries have independent full reference, threshold and restored checkpoint checks even if the candidate is slower. No production default change."
    def publish():write_report(output,report)
    report["preflight"]=screen_preflight(n,scale_screen);publish()
    if not report["preflight"]["allowed"]:
        report["status"]="blocked_memory";publish();raise RuntimeError("unchanged scale-specific memory admission refused")
    cfg,base,budget=create_streamed_workload(n,dev);cfg,_=condition(cfg,None,budget,"competitive")
    gpu=prepare_gpu_base(base,dev)
    c=NativeMetalLearningCircuit(cfg,target_block=True,projection_word=True,**COMMON)
    original=c._library
    libraries={k:GeometryLibrary(original,k) for k in names}
    counts={k:dict(steps=0,chunks=0,last_dispatches=0) for k in names}
    state=None;count=reward_count=pos=neg=0
    # Exact bitwise native output and restored canonical state at all candidate
    # chunk boundaries. Same initial state for every route, never retain >2 traces.
    for end,drive,signal in gpu_chunks(gpu,steps,chunk,dev):
        expected,reward=make_chunk(base,end-chunk,chunk,dev)
        assert torch.equal(drive,expected) and torch.equal(signal,reward)
        count+=drive.numel();reward_count+=signal.numel()
        pos+=int((signal>0).sum());neg+=int((signal<0).sum());del expected,reward
        before=cpu_sections(state.to_sections(cfg)) if state is not None else None
        standard=c.simulate(drive,initial_state=state,modulator=signal)
        for k,lib in libraries.items():
            c._library=lib
            start=(c.native_steps,c.native_chunk_calls)
            try:
                candidate=c.simulate(drive,initial_state=state,modulator=signal)
                exact(cfg,standard,candidate)
                if before is not None:assert_exact_sections(before,cpu_sections(state.to_sections(cfg)))
            finally:c._library=original
            counts[k]["steps"]+=c.native_steps-start[0]
            counts[k]["chunks"]+=c.native_chunk_calls-start[1]
            counts[k]["last_dispatches"]=c.last_native_dispatches
            del candidate
        state=standard.final_state
        del standard,drive,signal,before
    del state
    assert (count,reward_count,pos,neg)==(n*steps,steps,steps//16,steps//16)
    report["input_exact"]={"drive_positions":count,"reward_positions":reward_count,"positive":pos,"negative":neg}
    for k,d in counts.items():
        assert d==expected_calls(steps,chunk,1)
        report["exact_native"][k]={"full_outputs":"passed","checkpoint":"passed","spike_positions":count,"analog_positions":4*count,"native_calls":d}
    publish()
    calls={k:dict(steps=0,chunks=0,last_dispatches=0) for k in names}
    def execute(k):
        c._library=libraries[k]
        before=(c.native_steps,c.native_chunk_calls)
        try:
            result=stream_generated(c.simulate,gpu_chunks(gpu,steps,chunk,dev))
            torch.mps.synchronize()
        finally:c._library=original
        delta={"steps":c.native_steps-before[0],"chunks":c.native_chunk_calls-before[1],"last_dispatches":c.last_native_dispatches}
        assert delta==expected_calls(steps,chunk,1)
        for field in ("steps","chunks"):calls[k][field]+=delta[field]
        calls[k]["last_dispatches"]=delta["last_dispatches"]
        del result
    for k in names:execute(k)
    orders=sample_orders(names);samples={k:[] for k in names}
    for order in orders:
        for k in order:
            torch.mps.synchronize();start=time.perf_counter()
            execute(k)
            elapsed=time.perf_counter()-start
            assert math.isfinite(elapsed) and elapsed>0;samples[k].append(elapsed)
    assert calls=={k:expected_calls(steps,chunk,6) for k in names}
    report["timing"]={k:{"samples_seconds":v,"median_seconds":statistics.median(v),
                         "steps_s":steps/statistics.median(v),"neuron_steps_s":n*steps/statistics.median(v)} for k,v in samples.items()}
    report["sample_orders"]=orders;report["native_calls"]=calls
    report["paired"],report["selection"]=paired_selection(report["timing"],names);publish()
    selected=report["selection"]["selected"]
    report["independent_parity"]={};report["threshold"]={};final=None
    for k in (names if scale_screen else dict.fromkeys(("base",selected))):
        c._library=libraries[k]
        try:
            report["threshold"][k]=threshold(cfg,{"native":c},dev)["native"]
            p,state=check_tiled_chunks(cfg,gpu_chunks(gpu,steps,chunk,dev),steps,n*steps,TILE,_ref(cfg),c.simulate,lambda:None)
            sections=cpu_sections(state.to_sections(cfg));del state
            if final is None:final=sections
            else:assert_exact_sections(final,sections)
            report["independent_parity"][k]=p;publish()
        finally:c._library=original
    report["native_exact_checkpoint"]="passed";report["status"]="complete"
    validate_report(report,n,scale_screen);publish()

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--neurons",type=int,choices=(4096,N,131072),default=N)
    p.add_argument("--scale-screen",action="store_true")
    a=p.parse_args()
    screen_spec(a.neurons,a.scale_screen)
    if a.output.exists():raise FileExistsError("refuse to overwrite evidence")
    a.output.parent.mkdir(parents=True,exist_ok=True);torch.set_num_threads(2);run(a.output,a.neurons,a.scale_screen)
if __name__=="__main__":main()
