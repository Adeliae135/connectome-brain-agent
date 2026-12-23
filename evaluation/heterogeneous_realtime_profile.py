"""Bounded real-time bottleneck profile; no changes to simulation semantics."""
from __future__ import annotations

import argparse
from contextlib import ExitStack
import json
from pathlib import Path
import time
from unittest.mock import patch

import torch

from core.heterogeneous_adex_circuit import HeterogeneousCircuitState
from core.prepared_heterogeneous_circuit import PreparedFixedCircuit, PreparedLearningCircuit
from evaluation.heterogeneous_circuit_benchmark import DT_MS, SEED, _assert_sections, _sync
from evaluation.heterogeneous_learning_benchmark import learning_workload, condition, MODES, _device_parity
from evaluation.heterogeneous_learning_scaling import FIELDS,_chunks,_measure,_prepare,_ref,_stream,_tensor_bytes
from evaluation.matched_neural_step_benchmark import _metadata
from evaluation.realtime_metrics import realtime_metrics,edge_activity_metrics

STEPS=16
CHUNKS=(1,4,8,16)
SIZES=(4096,65536)
OPS=("aten::item","aten::_local_scalar_dense","aten::index_select","aten::index_add_","aten::scatter_add_",
     "aten::clone","aten::copy_","aten::stack","aten::cat","aten::isfinite","aten::all","aten::equal","aten::zeros")
PHASES=((PreparedFixedCircuit,"_check_static_graph"),(PreparedFixedCircuit,"_validate_checkpoint"),
        (PreparedFixedCircuit,"_capture_neuron"),(PreparedLearningCircuit,"_plasticity_valid"))


def bounds(sizes,chunks,modes,runs):
    if not sizes or len(sizes)>2 or len(set(sizes))!=len(sizes) or any(type(n) is not int or not 1<=n<=65536 for n in sizes):
        raise ValueError("use one or two unique sizes up to 65536")
    if not chunks or len(set(chunks))!=len(chunks) or any(type(n) is not int or n not in CHUNKS for n in chunks):
        raise ValueError("invalid chunk size")
    if not modes or len(set(modes))!=len(modes) or any(x not in MODES for x in modes):
        raise ValueError("invalid mode")
    if type(runs) is not int or not 1<=runs<=3:
        raise ValueError("invalid repetition count")


def activity(cfg,reference,steps):
    # Separate untimed CPU calculation: count outgoing edges of each
    # emitted spike, not actual unique delayed arrivals or FLOPs.
    spikes=reference.spikes.cpu().to(torch.int64)
    pre=cfg.connectivity.pre_indices.cpu()
    degrees=torch.bincount(pre,minlength=cfg.connectivity.n_pre)
    potential=int((spikes*degrees).sum())
    return edge_activity_metrics(potential,cfg.connectivity.edge_count,steps,int(spikes.sum()),cfg.connectivity.n_pre)


def parity(cfg,reference,call,drive,signal,chunk):
    state=None
    errors=dict.fromkeys(FIELDS,0.)
    restored=False
    trace_bytes=0
    for end,current,reward in _chunks(drive,signal,chunk):
        part=call(current,initial_state=state,modulator=reward)
        start=end-current.shape[0]
        for field in FIELDS:
            got=getattr(part,field)
            want=getattr(reference,field)[start:end]
            torch.testing.assert_close(got,want,rtol=1e-4,atol=2e-3)
            errors[field]=max(errors[field],float((got-want).abs().max()))
        if not torch.equal(part.spikes,reference.spikes[start:end]):
            raise AssertionError("chunk-specific spike mismatch")
        trace_bytes=max(trace_bytes,sum(getattr(part,k).numel()*getattr(part,k).element_size() for k in (*FIELDS,"spikes")))
        state=part.final_state
        if not restored and end<drive.shape[0]:
            sections=state.to_sections(cfg)
            state=HeterogeneousCircuitState.from_sections(sections,cfg,expected_logical_step=end)
            restored=True
            del sections
        del part
    a,b=state.to_sections(cfg),reference.final_state.to_sections(cfg)
    _assert_sections(a,b,rtol=1e-4,atol=2e-3)
    if chunk<drive.shape[0] and not restored:
        raise AssertionError("checkpoint restore was not tested")
    return {"full_trace_and_final_checkpoint":"passed","spike_mismatches":0,"max_abs_trace_errors":errors,
            "restored_continuation":"passed" if restored else "not_applicable_single_chunk",
            "checkpoint_tensor_bytes":_tensor_bytes(a),"max_chunk_trace_tensor_bytes":trace_bytes}


def instrument(call,drive,signal,chunk):
    """Separate instrumented pass; CPU host times are not GPU kernel times."""
    phases={name:{"calls":0,"inclusive_host_seconds":0.} for _,name in PHASES}
    def wrapper(original,name):
        def wrapped(self,*args,**kwargs):
            start=time.perf_counter()
            try:
                return original(self,*args,**kwargs)
            finally:
                phases[name]["calls"]+=1
                phases[name]["inclusive_host_seconds"]+=time.perf_counter()-start
        return wrapped
    with ExitStack() as stack:
        for cls,name in PHASES:
            stack.enter_context(patch.object(cls,name,wrapper(getattr(cls,name),name)))
        _sync(drive.device)
        start=time.perf_counter()
        final=_stream(call,drive,signal,chunk)
        _sync(drive.device)
        elapsed=time.perf_counter()-start
        del final
    profiler={}
    # A second pass measures host API/operator events only. No device GPU
    # time attribution, no timing comparison with instrumented execution.
    try:
        with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU]) as prof:
            state=_stream(call,drive,signal,chunk)
            _sync(drive.device)
        del state
        events=prof.key_averages()
        operators={x.key:{"calls":int(x.count),"self_cpu_seconds":float(x.self_cpu_time_total)/1e6} for x in events}
        ranked=sorted(operators.items(),key=lambda kv:-kv[1]["self_cpu_seconds"])[:15]
        profiler={"status":"measured_host_only","top_self_cpu_operators":dict(ranked),
                  "selected_operators":{k:operators.get(k,{"calls":0,"self_cpu_seconds":0.}) for k in OPS},
                  "all_operator_calls":sum(x["calls"] for x in operators.values())}
    except (RuntimeError,NotImplementedError) as exc:
        # If profiler is unsupported, report that separately, never replace
        # wall-clock data or invent a hardware result.
        profiler={"status":"unavailable","error":type(exc).__name__+": "+str(exc)[:300]}
    return {"instrumented_stream_seconds":elapsed,"inclusive_host_phase_times":phases,"operator_profile":profiler}


def run(device,*,sizes=SIZES,chunks=CHUNKS,modes=MODES,runs=2,profile=True):
    bounds(sizes,chunks,modes,runs)
    if (device.type=="cuda" and not torch.cuda.is_available()) or (device.type=="mps" and not torch.backends.mps.is_available()):
        raise RuntimeError("requested accelerator unavailable; no CPU fallback")
    report={"benchmark_kind":"heterogeneous_realtime_profile_v1","environment":_metadata(device),
            "config":{"seed":SEED,"steps":STEPS,"dt_ms":DT_MS,"edges_per_cell":16,"batch":1,"dtype":"float32","substeps":2,
                      "runs":runs,"chunk_sizes":list(chunks),"modes":list(modes),"sizes":list(sizes)},
            "accelerator_small_reference":_device_parity(device),"results":[],
            "limitations":["Synthetic matched pulsed stress; not cognitive, biological, or energy performance.",
                           "Warm timing retains runtime checks and full per-chunk trace; preparation separate.",
                           "Parity checks/section serialization/checkpoint restore and activity calculations outside timed passes.",
                           "Host phase times inclusive and nonadditive; CPU profiler does not measure actual GPU kernel time.",
                           "Potential outgoing spike edges count is a sparsity opportunity, not work actually skipped."]}
    if device.type=="cuda":
        report["environment"]["cuda_device_name"]=torch.cuda.get_device_name(device)
    for count in sizes:
        base,drive,rewards,budget=learning_workload(count,STEPS,device)
        for mode in modes:
            cfg,signal=condition(base,rewards,budget,mode)
            _sync(device)
            start=time.perf_counter()
            reference=_ref(cfg)(drive,modulator=signal)
            _sync(device)
            reference_seconds=time.perf_counter()-start
            act=activity(cfg,reference,STEPS)
            _sync(device)
            start=time.perf_counter()
            prepared=_prepare(cfg)
            _sync(device)
            preparation_seconds=time.perf_counter()-start
            checks={chunk:parity(cfg,reference,prepared,drive,signal,chunk) for chunk in chunks}
            del reference
            _sync(device)
            profile_row=None
            for chunk in chunks:
                check=checks[chunk]
                timed=_measure(prepared,drive,signal,chunk,runs)
                row={"neurons":count,"edges":cfg.connectivity.edge_count,"mode":mode,"chunk":chunk,
                     "preparation_seconds":preparation_seconds,"full_reference_seconds":reference_seconds,
                     "activity":act,"parity":check,"timing":timed,
                     "realtime":realtime_metrics(timed["median_seconds"],STEPS,count,DT_MS)}
                if profile and chunk==8:
                    profile_row=row
                report["results"].append(row)
            if profile_row is not None:
                profile_row["instrumentation"]=instrument(prepared,drive,signal,8)
            del prepared,cfg
    return report


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--device",choices=("cpu","mps","cuda"),required=True)
    p.add_argument("--sizes",nargs="+",type=int,default=SIZES)
    p.add_argument("--chunks",nargs="+",type=int,default=CHUNKS)
    p.add_argument("--modes",nargs="+",choices=MODES,default=MODES)
    p.add_argument("--runs",type=int,default=2)
    p.add_argument("--threads",type=int,default=2)
    p.add_argument("--no-profile",action="store_true")
    p.add_argument("--output",type=Path,required=True)
    a=p.parse_args()
    if not 1<=a.threads<=8:
        p.error("threads must be between 1 and 8")
    torch.set_num_threads(a.threads)
    r=run(torch.device(a.device),sizes=a.sizes,chunks=a.chunks,modes=a.modes,runs=a.runs,profile=not a.no_profile)
    a.output.parent.mkdir(parents=True,exist_ok=True)
    a.output.write_text(json.dumps(r,indent=2,allow_nan=False)+"\n",encoding="utf-8")
    print(json.dumps(r,indent=2,allow_nan=False))


if __name__=="__main__":
    main()
