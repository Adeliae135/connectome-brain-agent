"""Full prepared recurrent circuit benchmark: eager vs compiled dynamics.

Projection, learning and checkpoint/validation remain in their normal paths.
"""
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


def make_runtime(cfg, dynamics_mode):
    if cfg.plasticity_parameters is not None:
        obj=PreparedLearningCircuit(cfg,dynamics_mode=dynamics_mode)
        return obj,obj.simulate
    obj=PreparedFixedCircuit(cfg,dynamics_mode=dynamics_mode)
    def call(current,*,initial_state=None,modulator=None):
        return obj.simulate(current,initial_state=initial_state)
    return obj,call


@torch.no_grad()
def run(device,*,sizes=SIZES,modes=MODES,chunks=CHUNKS,runs=2,dynamics_mode='compiled'):
    if dynamics_mode not in ('compiled','compiled_precise'):
        raise ValueError('benchmark requires an explicit compiled dynamics mode')
    if not sizes or len(sizes)>2 or len(set(sizes))!=len(sizes) or any(n<1 or n>65536 for n in sizes):
        raise ValueError("invalid sizes")
    if not modes or len(set(modes))!=len(modes) or any(m not in MODES for m in modes):
        raise ValueError("invalid modes")
    if not chunks or len(set(chunks))!=len(chunks) or any(c not in CHUNKS for c in chunks) or not 1<=runs<=3:
        raise ValueError("invalid chunks or repetitions")
    if (device.type=="cuda" and not torch.cuda.is_available()) or (device.type=="mps" and not torch.backends.mps.is_available()):
        raise RuntimeError("requested accelerator unavailable; no fallback")
    import torch._dynamo as dynamo
    report={"benchmark_kind":"compiled_circuit_v1","environment":_metadata(device),
        "config":{"sizes":list(sizes),"modes":list(modes),"chunks":list(chunks),"steps":STEPS,"dt_ms":.2,
                  "substeps":2,"batch":1,"edges_per_cell":16,"runs":runs,"dynamics_mode":dynamics_mode},
        "accelerator_small_reference":_device_parity(device),"rows":[],
        "limitations":["Matched synthetic recurrent workloads, not cognition or biological fidelity.",
         "Only AdEx/conductance kernel compiled; existing projection and learning remain.",
         "Cold first one-step call includes compile/cache load plus normal runtime checks.",
         "Warm timing includes the full prepared simulation and boundary validation, excludes external restore checking.",
         "No warm speed reported for failed parity or compilation; no CPU/eager fallback."]}
    if device.type=="cuda":
        report["environment"]["cuda_device_name"]=torch.cuda.get_device_name(device)
    for n in sizes:
        base,drive,rewards,budget=learning_workload(n,STEPS,device)
        for mode in modes:
            cfg,signal=condition(base,rewards,budget,mode)
            reference=_ref(cfg)(drive,modulator=signal)
            act=activity(cfg,reference,STEPS)
            _sync(device); start=time.perf_counter(); eager_obj,eager=make_runtime(cfg,"eager"); _sync(device)
            eager_prepare=time.perf_counter()-start
            # Standalone benchmark isolation, never reset production caches in
            # the runtime. Each compile cold call may reuse compiler disk cache.
            dynamo.reset()
            _sync(device); start=time.perf_counter(); compiled_obj,compiled=make_runtime(cfg,dynamics_mode); _sync(device)
            compiled_prepare=time.perf_counter()-start
            _sync(device); start=time.perf_counter()
            first=compiled(drive[:1],modulator=None if signal is None else signal[:1])
            _sync(device); cold=time.perf_counter()-start
            del first
            if compiled_obj.dynamics_backend_compile_calls<1:
                raise AssertionError("no compiler backend invocation")
            checks={c:{"eager":parity(cfg,reference,eager,drive,signal,c),
                       "compiled":parity(cfg,reference,compiled,drive,signal,c)} for c in chunks}
            del reference
            for chunk in chunks:
                a=_measure(eager,drive,signal,chunk,runs)
                count=compiled_obj.dynamics_backend_compile_calls
                b=_measure(compiled,drive,signal,chunk,runs)
                if compiled_obj.dynamics_backend_compile_calls!=count:
                    raise AssertionError("compiler recompiled during warm measurement")
                report["rows"].append({"neurons":n,"edges":cfg.connectivity.edge_count,"mode":mode,"chunk":chunk,
                    "activity":act,"parity":checks[chunk],"eager_preparation_seconds":eager_prepare,
                    "compiled_preparation_seconds":compiled_prepare,"compiled_cold_one_step_seconds":cold,
                    "backend_compile_calls":count,"warm_recompile":False,"eager_timing":a,"compiled_timing":b,
                    "eager_steps_s":STEPS/a["median_seconds"],"compiled_steps_s":STEPS/b["median_seconds"],
                    "speedup":a["median_seconds"]/b["median_seconds"]})
            del eager_obj,compiled_obj,eager,compiled
    return report


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--device",choices=("cpu","mps","cuda"),required=True)
    p.add_argument("--sizes",nargs="+",type=int,default=SIZES)
    p.add_argument("--modes",nargs="+",choices=MODES,default=MODES)
    p.add_argument("--chunks",nargs="+",type=int,default=CHUNKS)
    p.add_argument("--runs",type=int,default=2)
    p.add_argument("--dynamics-mode",choices=("compiled","compiled_precise"),default="compiled")
    p.add_argument("--output",type=Path,required=True)
    a=p.parse_args()
    torch.set_num_threads(2)
    report=run(torch.device(a.device),sizes=a.sizes,modes=a.modes,chunks=a.chunks,runs=a.runs,dynamics_mode=a.dynamics_mode)
    a.output.parent.mkdir(exist_ok=True,parents=True)
    a.output.write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")
    print(json.dumps(report,allow_nan=False))


if __name__=="__main__":
    main()
