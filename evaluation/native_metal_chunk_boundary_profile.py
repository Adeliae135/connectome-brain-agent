"""Opt-in matched Metal chunk-boundary diagnostic, separate from warm timing.

Host wall intervals and optional MPS event stream interval are not exclusive
GPU kernel or command-buffer execution times. No per-step waits, no runtime
default or precision changes. Verify every profiled output before reporting.
"""
import argparse
import json
import hashlib
import math
from pathlib import Path
import statistics
import time

import torch
from evaluation.native_metal_learning_chunk import NativeMetalLearningCircuit
from evaluation.native_metal_learning_profile import event_interval_available, marker_control, exact
from evaluation.native_metal_packed_long2048 import (
    N, STEPS, CHUNKS, TILE, planning_packed_long, preflight_packed_long, verify_report,
)
from evaluation.native_metal_combined_scale import COMMON, expected_calls
from evaluation.native_metal_streamed_drive import create_streamed_workload
from evaluation.native_metal_gpu_drive import prepare_gpu_base, gpu_chunks
from evaluation.heterogeneous_learning_benchmark import condition
from evaluation.native_metal_tiled_validation import cpu_sections, assert_exact_sections
from evaluation.native_cuda_scaled_shard import write_report
from evaluation.matched_neural_step_benchmark import _metadata

MARKS=("public_enter","native_enter","packed_ready","submitted",
       "dispatch_complete","native_exit","public_exit")
PHASES=("public_setup","native_guard_and_pack","submission",
        "tail_wait","native_unpack_and_validity","public_finish")
EVENT_ERRORS=(RuntimeError,AttributeError,TypeError,ValueError)

class BoundaryProbe:
    """One chunk's fixed boundary markers; only six fixed boundary synchronizations."""
    def __init__(self,sync,clock=time.perf_counter,event_factory=None):
        self.sync=sync
        self.clock=clock
        self.event_factory=event_factory
        self.times=[]
        self.event_pair=None
        self.event_error=None

    def mark(self,name):
        if len(self.times)>=len(MARKS) or name!=MARKS[len(self.times)]:
            raise RuntimeError("unexpected profile boundary order")
        if name!="submitted":
            self.sync()
        now=self.clock()
        if not math.isfinite(now) or (self.times and now<self.times[-1]):
            raise RuntimeError("invalid boundary clock")
        self.times.append(now)

    def start_dispatch(self):
        self.mark("packed_ready")
        if self.event_factory is not None:
            try:
                a,b=self.event_factory(),self.event_factory()
                a.record()
                self.event_pair=(a,b)
            except EVENT_ERRORS as exc:
                self.event_error=type(exc).__name__
                self.event_pair=None

    def finish_dispatch(self):
        self.mark("submitted")
        if self.event_pair is not None:
            try:
                self.event_pair[1].record()
            except EVENT_ERRORS as exc:
                self.event_error=type(exc).__name__
                self.event_pair=None
        self.mark("dispatch_complete")

    def report(self):
        if len(self.times)!=len(MARKS):
            raise RuntimeError("incomplete chunk profile")
        values=[(b-a)*1000. for a,b in zip(self.times[:-1],self.times[1:],strict=True)]
        elapsed=None
        if self.event_pair is not None:
            try:
                a,b=self.event_pair
                value=float(a.elapsed_time(b))
                if math.isfinite(value) and value>0:
                    elapsed=value
                else:
                    self.event_error="nonpositive or nonfinite event interval"
            except EVENT_ERRORS as exc:
                self.event_error=type(exc).__name__
        return {"wall_ms":dict(zip(PHASES,values,strict=True)),
                "profiled_public_ms":(self.times[-1]-self.times[0])*1000.,
                "mps_event_stream_ms":elapsed,"mps_event_error":self.event_error}

class BoundaryLibrary:
    """Pass through every dispatch; only bracket the first integration and final flush."""
    def __init__(self,library,probe):
        self._library=library
        self._probe=probe
        self._entered=False
        self._finished=False

    def integrate_step(self,*args,**kwargs):
        if self._entered:
            raise RuntimeError("duplicate first-dispatch marker")
        self._entered=True
        self._probe.start_dispatch()
        fn=self._library.integrate_step
        # Subsequent integration calls use the existing original method.
        self.integrate_step=fn
        return fn(*args,**kwargs)

    def finish_post_history(self,*args,**kwargs):
        if not self._entered or self._finished:
            raise RuntimeError("unexpected final-dispatch marker")
        self._finished=True
        result=self._library.finish_post_history(*args,**kwargs)
        self._probe.finish_dispatch()
        return result

    def __getattr__(self,name):
        return getattr(self._library,name)

class ProfiledMetalLearningCircuit(NativeMetalLearningCircuit):
    """Benchmark-only subclass; ordinary circuit code and shader are unchanged."""
    _boundary_probe=None

    def profile_simulate(self,current,*,initial_state=None,modulator=None,event_enabled=False):
        if self._boundary_probe is not None:
            raise RuntimeError("nested boundary diagnostic")
        probe=BoundaryProbe(torch.mps.synchronize,
                            event_factory=(lambda:torch.mps.Event(enable_timing=True)) if event_enabled else None)
        probe.mark("public_enter")
        self._boundary_probe=probe
        try:
            trace=self.simulate(current,initial_state=initial_state,modulator=modulator)
            probe.mark("public_exit")
            return trace,probe.report()
        finally:
            self._boundary_probe=None

    def _run_tensor_chunk(self,*args,**kwargs):
        probe=self._boundary_probe
        if probe is None:
            return super()._run_tensor_chunk(*args,**kwargs)
        original=self._library
        probe.mark("native_enter")
        proxy=BoundaryLibrary(original,probe)
        self._library=proxy
        try:
            result=super()._run_tensor_chunk(*args,**kwargs)
            if not proxy._finished:
                raise RuntimeError("native final flush not observed")
            probe.mark("native_exit")
            return result
        finally:
            self._library=original

def summarize(rows):
    if not rows:
        raise ValueError("no profile rows")
    wall={k:sum(r["wall_ms"][k] for r in rows) for k in PHASES}
    values=[r["mps_event_stream_ms"] for r in rows]
    return {"wall_ms":wall,"profiled_public_ms":sum(r["profiled_public_ms"] for r in rows),
            "input_generation_ms":sum(r["input_generation_ms"] for r in rows),
            "mps_event_stream_ms":sum(values) if all(v is not None for v in values) else None,
            "mps_event_valid_chunks":sum(v is not None for v in values)}

def verify_profile(d,n):
    assert d["status"]=="complete" and d["environment"]["device_type"]=="mps" and d["environment"]["mps_available"]
    assert d["condition"]=={"neurons":n,"edges":n*16,"steps":STEPS,"chunks":{"short":512,"long":1024},"reference_tile":TILE,"learning":"competitive"}
    assert d["preflight"]["allowed"] and d["native_exact_checkpoint"]=="passed"
    assert all(d["preflight"][k]==v for k,v in planning_packed_long(n).items())
    assert len(d["baseline_sha256"])==64 and len(d["marker_control_ms"])==16
    assert all(math.isfinite(v) and v>=0 for v in d["marker_control_ms"])
    assert d["profile_order"]==["short","long"] and d["baseline_warm_report_verified"]
    for k,c in zip(("short","long"),CHUNKS,strict=True):
        rows=d["profile"][k]["chunks"]
        assert len(rows)==STEPS//c and d["profile"][k]["exact_full_outputs"]=="passed"
        assert d["profile"][k]["input_positions"]==n*STEPS
        assert d["profile"][k]["native_calls"]==expected_calls(STEPS,c,2)
        for i,r in enumerate(rows):
            assert r["logical_end"]==(i+1)*c and r["steps"]==c
            assert set(r["wall_ms"])==set(PHASES)
            assert all(math.isfinite(v) and v>=0 for v in r["wall_ms"].values())
            assert math.isfinite(r["profiled_public_ms"]) and r["profiled_public_ms"]>0
            assert math.isclose(sum(r["wall_ms"].values()),r["profiled_public_ms"],rel_tol=1e-8,abs_tol=1e-8)
            assert math.isfinite(r["input_generation_ms"]) and r["input_generation_ms"]>=0
            v=r["mps_event_stream_ms"]
            if v is not None:
                assert d["event_capability"]["supported"] and math.isfinite(v) and v>0 and r["mps_event_error"] is None
            elif d["event_capability"]["supported"]:
                assert r["mps_event_error"]
        assert d["profile"][k]["summary"]==summarize(rows)

@torch.no_grad()
def run(output,baseline,n=N):
    # Require the fresh, complete uninstrumented paired run for this condition.
    baseline_bytes=baseline.read_bytes()
    prior=json.loads(baseline_bytes)
    verify_report(prior,n)
    dev=torch.device("mps")
    if not torch.backends.mps.is_available():
        raise RuntimeError("actual MPS required")
    report={"benchmark_kind":"native_metal_chunk_boundary_profile_v1","environment":_metadata(dev),
            "status":"in_progress","condition":prior["condition"],"baseline_warm_report_verified":True,
            "baseline_sha256":hashlib.sha256(baseline_bytes).hexdigest(),"baseline_timing":prior["timing"],"baseline_paired":prior["paired"],
            "limitations":["Separate diagnostic pass; warm paired throughput is the uninstrumented baseline.",
               "Synchronized wall phases partition profiled public latency only; preparation includes GPU work, submission includes driver backpressure, tail wait is not total GPU time.",
               "MPS event interval, when available, is an observed stream interval including scheduling/marker effects, not exclusive kernel or command-buffer time. No per-step synchronization, no bandwidth inference.",
               "Input-generation wall time is separate; numerical comparisons are outside phase timings."],
            "profile":{}}
    def publish():write_report(output,report)
    p=preflight_packed_long(n);report["preflight"]=p;publish()
    if not p["allowed"]:
        report["status"]="blocked_memory";publish();raise RuntimeError("unchanged packed-long memory admission refused")
    supported,reason=event_interval_available()
    try:
        control=marker_control("mps_event" if supported else "synchronized_wall")
    except EVENT_ERRORS as exc:
        if not supported:raise
        supported=False;reason="event marker control failed: "+type(exc).__name__
        control=marker_control("synchronized_wall")
    report["event_capability"]={"supported":supported,"reason":reason}
    report["marker_control_ms"]=control
    cfg,base,budget=create_streamed_workload(n,dev);cfg,_=condition(cfg,None,budget,"competitive")
    gpu=prepare_gpu_base(base,dev)
    c=ProfiledMetalLearningCircuit(cfg,target_block=True,projection_word=True,**COMMON)
    report["profile_order"]=["short","long"]
    final=None
    for k,chunk in zip(report["profile_order"],CHUNKS,strict=True):
        rows=[];state=None;positions=0
        start_counts=(c.native_steps,c.native_chunk_calls)
        source=iter(gpu_chunks(gpu,STEPS,chunk,dev))
        for _ in range(STEPS//chunk):
            torch.mps.synchronize();start=time.perf_counter()
            end,drive,signal=next(source)
            torch.mps.synchronize();gen=(time.perf_counter()-start)*1000.
            before=cpu_sections(state.to_sections(cfg)) if state is not None else None
            # Exact same initial public state and input, no change to any check.
            standard=c.simulate(drive,initial_state=state,modulator=signal)
            measured,row=c.profile_simulate(drive,initial_state=state,modulator=signal,event_enabled=supported)
            exact(cfg,standard,measured)
            if before is not None:
                assert_exact_sections(before,cpu_sections(state.to_sections(cfg)))
            state=standard.final_state
            row.update(logical_end=end,steps=chunk,input_generation_ms=gen)
            positions+=drive.numel();rows.append(row)
            del standard,measured,drive,signal,before
        try:next(source)
        except StopIteration:pass
        else:raise AssertionError("unexpected additional input chunk")
        sections=cpu_sections(state.to_sections(cfg));del state
        if final is None:final=sections
        else:assert_exact_sections(final,sections)
        counts={"steps":c.native_steps-start_counts[0],"chunks":c.native_chunk_calls-start_counts[1],"last_dispatches":c.last_native_dispatches}
        assert counts==expected_calls(STEPS,chunk,2)
        report["profile"][k]={"chunks":rows,"summary":summarize(rows),"exact_full_outputs":"passed","input_positions":positions,"native_calls":counts}
        publish()
    report["native_exact_checkpoint"]="passed"
    report["status"]="complete"
    verify_profile(report,n);publish()

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output",required=True,type=Path);p.add_argument("--baseline",required=True,type=Path)
    p.add_argument("--neurons",type=int,choices=(4096,N),default=N)
    a=p.parse_args()
    if a.output.exists():raise FileExistsError("refuse to overwrite evidence")
    a.output.parent.mkdir(parents=True,exist_ok=True);torch.set_num_threads(2)
    run(a.output,a.baseline,a.neurons)

if __name__=="__main__":main()
