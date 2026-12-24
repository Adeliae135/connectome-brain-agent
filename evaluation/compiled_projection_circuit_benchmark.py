"""Matched full circuit benchmark isolating compiled group projection."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import time
import torch
from core.prepared_heterogeneous_circuit import PreparedFixedCircuit, PreparedLearningCircuit
from evaluation.heterogeneous_learning_benchmark import learning_workload, condition, MODES, _device_parity
from evaluation.heterogeneous_learning_scaling import _ref, _measure
from evaluation.heterogeneous_realtime_profile import activity, parity, STEPS
from evaluation.heterogeneous_circuit_benchmark import _sync
from evaluation.matched_neural_step_benchmark import _metadata

SIZES=(4096,65536)
CHUNKS=(8,16)


def make_runtime(cfg, projection_mode, dynamics_mode="compiled_precise"):
    if cfg.plasticity_parameters is not None:
        obj=PreparedLearningCircuit(cfg,projection_mode=projection_mode,dynamics_mode=dynamics_mode)
        return obj,obj.simulate
    obj=PreparedFixedCircuit(cfg,projection_mode=projection_mode,dynamics_mode=dynamics_mode)
    def call(current,*,initial_state=None,modulator=None):
        return obj.simulate(current,initial_state=initial_state)
    return obj,call


def counts(obj):
    return (obj.dynamics_backend_compile_calls,obj.projection_backend_compile_calls)


@torch.no_grad()
def run(device,*,sizes=SIZES,modes=MODES,chunks=CHUNKS,runs=2):
    if not sizes or len(sizes)>2 or len(set(sizes))!=len(sizes) or any(n<1 or n>65536 for n in sizes):
        raise ValueError("invalid sizes")
    if not modes or len(set(modes))!=len(modes) or any(m not in MODES for m in modes):
        raise ValueError("invalid modes")
    if not chunks or len(set(chunks))!=len(chunks) or any(c not in CHUNKS for c in chunks) or not 1<=runs<=3:
        raise ValueError("invalid chunks or repetitions")
    if device.type=="cuda" and not torch.cuda.is_available() or device.type=="mps" and not torch.backends.mps.is_available():
        raise RuntimeError("requested accelerator unavailable; no fallback")
    import torch._dynamo as dynamo
    report={"benchmark_kind":"compiled_projection_circuit_v1","environment":_metadata(device),
        "config":{"sizes":list(sizes),"modes":list(modes),"chunks":list(chunks),"steps":STEPS,"dt_ms":.2,
                  "substeps":2,"batch":1,"edges_per_cell":16,"runs":runs,"dynamics_mode":"compiled_precise",
                  "baseline_projection":"dense","candidate_projection":"compiled_group"},
        "accelerator_small_reference":_device_parity(device),"rows":[],
        "limitations":["Synthetic recurrent workloads, not cognition or biological fidelity.",
         "Both paths use the same explicit precision-preserving dynamics compiler; only projection differs.",
         "Warm timing includes full prepared runtime and boundary validation, excludes restore checking.",
         "No timing reported unless full parity and actual compilation pass; no fallback."]}
    if device.type=="cuda":
        report["environment"]["cuda_device_name"]=torch.cuda.get_device_name(device)
    for n in sizes:
        base,drive,rewards,budget=learning_workload(n,STEPS,device)
        for mode in modes:
            cfg,signal=condition(base,rewards,budget,mode)
            ref=_ref(cfg)(drive,modulator=signal)
            act=activity(cfg,ref,STEPS)
            dynamo.reset()
            runtimes={}
            preparation={}
            cold={}
            for label,projection in (("baseline","dense"),("candidate","compiled_group")):
                _sync(device); start=time.perf_counter()
                obj,call=make_runtime(cfg,projection)
                _sync(device); preparation[label]=time.perf_counter()-start
                _sync(device); start=time.perf_counter()
                first=call(drive[:1],modulator=None if signal is None else signal[:1])
                _sync(device); cold[label]=time.perf_counter()-start
                del first
                d,p=counts(obj)
                if d<1 or (label=="candidate" and p<1) or (label=="baseline" and p!=0):
                    raise AssertionError("required compiler backend was not invoked")
                runtimes[label]=(obj,call)
            checks={c:{label:parity(cfg,ref,call,drive,signal,c)
                       for label,(obj,call) in runtimes.items()} for c in chunks}
            del ref
            for chunk in chunks:
                timings={}
                before={label:counts(obj) for label,(obj,call) in runtimes.items()}
                for label,(obj,call) in runtimes.items():
                    timings[label]=_measure(call,drive,signal,chunk,runs)
                if before!={label:counts(obj) for label,(obj,call) in runtimes.items()}:
                    raise AssertionError("compiler recompiled during warm timing")
                a,b=(timings[k]["median_seconds"] for k in ("baseline","candidate"))
                report["rows"].append({"neurons":n,"edges":cfg.connectivity.edge_count,"mode":mode,"chunk":chunk,
                    "activity":act,"parity":checks[chunk],"preparation_seconds":preparation,
                    "cold_one_step_seconds":cold,"backend_compile_calls":before,"warm_recompile":False,
                    "baseline_timing":timings["baseline"],"candidate_timing":timings["candidate"],
                    "baseline_steps_s":STEPS/a,"candidate_steps_s":STEPS/b,"speedup":a/b})
            del runtimes,obj,call
    return report


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--device",choices=("cpu","mps","cuda"),required=True)
    p.add_argument("--sizes",nargs="+",type=int,default=SIZES)
    p.add_argument("--modes",nargs="+",choices=MODES,default=MODES)
    p.add_argument("--chunks",nargs="+",type=int,default=CHUNKS)
    p.add_argument("--runs",type=int,default=2)
    p.add_argument("--output",type=Path,required=True)
    a=p.parse_args()
    torch.set_num_threads(2)
    report=run(torch.device(a.device),sizes=a.sizes,modes=a.modes,chunks=a.chunks,runs=a.runs)
    a.output.parent.mkdir(exist_ok=True,parents=True)
    a.output.write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")
    print(json.dumps(report,allow_nan=False))


if __name__=="__main__":
    main()
