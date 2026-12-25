"""Separate instrumented Metal stage intervals and uninstrumented throughput."""
import argparse
import math
from pathlib import Path
import statistics
import time
from collections import Counter
import torch
from core.heterogeneous_adex_circuit import HeterogeneousCircuitState
from evaluation.native_metal_learning_chunk import NativeMetalLearningCircuit
from evaluation.native_metal_learning_long_benchmark import preflight
from evaluation.heterogeneous_learning_benchmark import learning_workload,condition
from evaluation.heterogeneous_learning_scaling import _check,_ref,_stream
from evaluation.heterogeneous_circuit_benchmark import _sync,_assert_sections
from evaluation.native_cuda_learning_scale_benchmark import threshold
from evaluation.native_cuda_scaled_shard import write_report
from evaluation.matched_neural_step_benchmark import _metadata

N=65536
STEPS=256
CHUNK=128
PROBE=32
REPEATS=5
PROFILE_REPS=3
STAGES=("integrate_step","emit_project","update_edge","apply_budget","finish_post_history")

def expected_probe_counts():
    return {"integrate_step":PROBE,"emit_project":PROBE,"update_edge":PROBE,
        "apply_budget":PROBE//8,"finish_post_history":1}

def finite_samples(values):
    if not values or any(not math.isfinite(x) or x<0 for x in values):
        raise RuntimeError("invalid stage time")
    return values

def event_interval_available():
    # A real capability probe, not an assumption based on API presence.
    if not hasattr(torch.mps,"Event"):return False,"MPS Event unavailable"
    try:
        a=torch.mps.Event(enable_timing=True);b=torch.mps.Event(enable_timing=True)
        x=torch.ones(1024,device="mps")
        a.record();y=x+x;b.record();b.synchronize()
        elapsed=float(a.elapsed_time(b));finite_samples([elapsed])
        if elapsed<=0:return False,"nonpositive event interval"
        return True,None
    except (RuntimeError,AttributeError,TypeError) as exc:
        return False,type(exc).__name__+": "+str(exc)[:160]

class StageProbe:
    """Proxy only one stage at a time; never replace its actual execution."""
    def __init__(self,library,target,mode):
        if target not in STAGES or mode not in ("mps_event","synchronized_wall"):
            raise ValueError("invalid diagnostic stage/mode")
        self.library=library;self.target=target;self.mode=mode
        self.records=[];self.calls=Counter()
    def __getattr__(self,key):
        fn=getattr(self.library,key)
        if key not in STAGES:return fn
        def wrapped(*args,**kwargs):
            self.calls[key]+=1
            if key!=self.target:return fn(*args,**kwargs)
            if self.mode=="mps_event":
                a=torch.mps.Event(enable_timing=True);b=torch.mps.Event(enable_timing=True)
                a.record();result=fn(*args,**kwargs);b.record();self.records.append((a,b))
            else:
                torch.mps.synchronize();start=time.perf_counter()
                result=fn(*args,**kwargs);torch.mps.synchronize()
                self.records.append((time.perf_counter()-start)*1000.)
            return result
        return wrapped
    def values(self):
        torch.mps.synchronize()
        if self.mode=="mps_event":return finite_samples([float(a.elapsed_time(b)) for a,b in self.records])
        return finite_samples(list(self.records))

def marker_control(mode):
    values=[]
    for _ in range(16):
        if mode=="mps_event":
            a=torch.mps.Event(enable_timing=True);b=torch.mps.Event(enable_timing=True)
            a.record();b.record();b.synchronize();values.append(float(a.elapsed_time(b)))
        else:
            torch.mps.synchronize();start=time.perf_counter();torch.mps.synchronize()
            values.append((time.perf_counter()-start)*1000.)
    return finite_samples(values)

def exact(cfg,a,b):
    for k in ("voltage_mV","adaptation_pA","excitatory_current_pA","inhibitory_current_pA","spikes"):
        x,y=getattr(a,k),getattr(b,k);assert torch.equal(x,y)
        if x.is_floating_point():assert torch.equal(torch.signbit(x),torch.signbit(y))
    _assert_sections(a.final_state.to_sections(cfg),b.final_state.to_sections(cfg),rtol=0,atol=0)

def probe(cfg,circuit,drive,signal,state,mode):
    original=circuit._library
    before=state.to_sections(cfg)
    expected=expected_probe_counts()
    warm=circuit.simulate(drive,initial_state=state,modulator=signal)
    torch.mps.synchronize()
    uninstrumented=[]
    for _ in range(PROFILE_REPS):
        torch.mps.synchronize();t=time.perf_counter()
        normal=circuit.simulate(drive,initial_state=state,modulator=signal)
        torch.mps.synchronize();uninstrumented.append((time.perf_counter()-t)*1000.)
        exact(cfg,warm,normal)
    stages={}
    for stage in STAGES:
        elapsed=[];wall=[]
        for _ in range(PROFILE_REPS):
            wrapper=StageProbe(original,stage,mode)
            try:
                circuit._library=wrapper
                torch.mps.synchronize();t=time.perf_counter()
                actual=circuit.simulate(drive,initial_state=state,modulator=signal)
                torch.mps.synchronize();wall.append((time.perf_counter()-t)*1000.)
                values=wrapper.values()
            finally:circuit._library=original
            assert dict(wrapper.calls)==expected and len(values)==expected[stage]
            exact(cfg,warm,actual)
            elapsed.append(values)
        sample_totals=[sum(x) for x in elapsed]
        stages[stage]={"calls_per_probe":expected[stage],"samples_ms":elapsed,
            "median_interval_sum_ms":statistics.median(sample_totals),
            "median_per_call_ms":statistics.median([x for v in elapsed for x in v]),
            "instrumented_chunk_ms":finite_samples(wall)}
    _assert_sections(before,state.to_sections(cfg),rtol=0,atol=0)
    return {"mode":mode,"probe_steps":PROBE,"restored_checkpoint":"passed","exact_output":"passed",
        "uninstrumented_chunk_ms":finite_samples(uninstrumented),"stages":stages}

@torch.no_grad()
def run(output):
    device=torch.device("mps")
    if not torch.backends.mps.is_available():raise RuntimeError("actual MPS required")
    report={"benchmark_kind":"native_metal_learning_stage_profile_v1","environment":_metadata(device),
        "status":"in_progress","condition":{"neurons":N,"edges":N*16,"steps":STEPS,"chunk":CHUNK,
            "learning":"competitive","activity":"stress"},
        "limitations":["Full warm timing and stage probes are separate experiments.",
            "Each stage is instrumented separately. GPU event markers or per-call synchronization perturb scheduling; intervals include measurement overhead and are not additive uninstrumented GPU durations.",
            "Marker control is reported without subtracting it. No precision/default or cognition claim."],
        "parity":{}}
    def publish():write_report(output,report)
    p=preflight(STEPS);estimate=max(p["estimate_bytes"],3*1024**3)
    p=dict(p,estimate_bytes=estimate,allowed=p["state_allowed"] and min(p["host_available_bytes"],p["mps_recommended_bytes"]-p["mps_driver_allocated_bytes"])>=estimate)
    report["preflight"]=p;publish()
    if not p["allowed"]:
        report["status"]="blocked_memory";publish();raise RuntimeError("MPS memory preflight blocked")
    cfg,drive,reward,budget=learning_workload(N,STEPS,device)
    cfg,signal=condition(cfg,reward,budget,"competitive")
    assert cfg.connectivity.edge_count==N*16 and cfg.max_delay==4
    assert (int((signal!=0).sum()),int((signal<0).sum()))==(32,16)
    methods={"plain":NativeMetalLearningCircuit(cfg),
             "single":NativeMetalLearningCircuit(cfg,single_pass_projection=True),
             "combined":NativeMetalLearningCircuit(cfg,single_pass_projection=True,packed_edge_indices=True)}
    report["threshold"]=threshold(cfg,methods,device);publish()
    for k,c in methods.items():
        report["current"]={"validation":k};publish()
        report["parity"][k]=_check(cfg,drive,signal,CHUNK,_ref(cfg),c.simulate)
        print("PASSED",k,flush=True);publish()
    assert len({p["spikes"] for p in report["parity"].values()})==1
    assert len({p["changed_batch_edges"] for p in report["parity"].values()})==1
    before={k:(c.native_steps,c.native_chunk_calls) for k,c in methods.items()}
    for c in methods.values():_stream(c.simulate,drive,signal,CHUNK)
    _sync(device)
    timings={k:[] for k in methods};names=tuple(methods);orders=[]
    for i in range(REPEATS):
        order=tuple(names[(i+j)%len(names)] for j in range(len(names)))
        if i%2:order=tuple(reversed(order))
        orders.append(order)
        for k in order:
            _sync(device);start=time.perf_counter();a=_stream(methods[k].simulate,drive,signal,CHUNK)
            _sync(device);v=time.perf_counter()-start;del a
            assert v>0 and math.isfinite(v);timings[k].append(v)
    counts={}
    for k,c in methods.items():
        s,h=before[k];counts[k]={"steps":c.native_steps-s,"chunks":c.native_chunk_calls-h,"last_dispatches":c.last_native_dispatches}
        assert counts[k]=={"steps":1536,"chunks":12,"last_dispatches":401}
    report["timing"]={k:{"samples_seconds":v,"median_seconds":statistics.median(v),"steps_s":STEPS/statistics.median(v),
        "neuron_steps_s":N*STEPS/statistics.median(v)} for k,v in timings.items()}
    report["native_calls"]=counts;report["sample_orders"]=orders;report["paired"]={}
    for a,b in (("plain","single"),("single","combined"),("plain","combined")):
        rs=[x/y for x,y in zip(timings[a],timings[b],strict=True)]
        report["paired"][b+"_vs_"+a]={"ratios":rs,"median_ratio":statistics.median(rs),"faster_pairs":sum(x>1 for x in rs)}
    publish()
    supported,reason=event_interval_available()
    mode="mps_event" if supported else "synchronized_wall"
    report["event_capability"]={"supported":supported,"reason":reason}
    report["marker_control_ms"]=marker_control(mode)
    report["profile"]={}
    # One restored prefix shared across methods; check exact outputs for each probe.
    prefix=methods["plain"].simulate(drive[:CHUNK],modulator=signal[:CHUNK]).final_state
    state=HeterogeneousCircuitState.from_sections(prefix.to_sections(cfg),cfg,expected_logical_step=CHUNK)
    for k,c in methods.items():
        report["current"]={"profile":k};publish()
        report["profile"][k]=probe(cfg,c,drive[CHUNK:CHUNK+PROBE],signal[CHUNK:CHUNK+PROBE],state,mode)
        print("PROFILE PASSED",k,flush=True);publish()
    report.pop("current",None);report["status"]="complete";publish()

def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument("--output",required=True,type=Path)
    args=parser.parse_args();torch.set_num_threads(2)
    args.output.parent.mkdir(parents=True,exist_ok=True)
    if args.output.exists():raise FileExistsError("refuse to overwrite evidence")
    run(args.output)
if __name__=="__main__":main()
