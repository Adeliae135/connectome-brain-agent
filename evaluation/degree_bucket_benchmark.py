"""Whole-circuit CPU/MPS/CUDA matched degree bucket projection benchmark."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import time
import torch

from core.prepared_heterogeneous_circuit import PreparedFixedCircuit, PreparedLearningCircuit
from core.degree_bucket_projection import layout_stats
from evaluation.heterogeneous_circuit_benchmark import DT_MS, SEED
from evaluation.heterogeneous_learning_benchmark import condition, learning_workload
from evaluation.heterogeneous_learning_scaling import _measure, _ref
from evaluation.heterogeneous_realtime_profile import activity, parity
from evaluation.matched_neural_step_benchmark import _metadata
from evaluation.heterogeneous_circuit_benchmark import _sync

STEPS=16


def prepared(cfg, mode):
    if cfg.plasticity_parameters is None:
        c=PreparedFixedCircuit(cfg,projection_mode=mode)
        def call(current,*,initial_state=None,modulator=None):
            return c.simulate(current,initial_state=initial_state)
    else:
        c=PreparedLearningCircuit(cfg,projection_mode=mode)
        call=c.simulate
    return c,call


def run(device,*,sizes=(4096,65536),modes=("fixed","competitive"),chunks=(8,16),runs=3):
    if not sizes or len(sizes)>2 or len(set(sizes))!=len(sizes) or any(type(n) is not int or not 1<=n<=65536 for n in sizes):
        raise ValueError("invalid sizes")
    if not modes or len(modes)!=len(set(modes)) or any(m not in ("fixed","pair","reward","competitive") for m in modes):
        raise ValueError("invalid modes")
    if not chunks or len(chunks)!=len(set(chunks)) or any(c not in (8,16) for c in chunks) or not 1<=runs<=3:
        raise ValueError("invalid benchmark scope")
    if (device.type=="mps" and not torch.backends.mps.is_available()) or (device.type=="cuda" and not torch.cuda.is_available()):
        raise RuntimeError("requested accelerator unavailable; no CPU fallback")
    report={"benchmark_kind":"degree_bucket_projection_v1","environment":_metadata(device),
            "config":{"steps":STEPS,"dt_ms":DT_MS,"seed":SEED,"batch":1,"dtype":"float32","substeps":2,
                      "edges_per_cell":16,"sizes":list(sizes),"modes":list(modes),"chunks":list(chunks),"runs":runs},
            "rows":[],"limitations":["Synthetic stress workload; not biological or cognitive validation.",
                 "No active-edge pruning; degree buckets reduce scatter conflicts, not edge arithmetic.",
                 "Reduction may reassociate; existing tolerances and exact spike/checkpoint validation retained.",
                 "Extra static tensor bytes reported, not peak device allocation; separate memory pass.",
                 "No default promotion without meaningful actual whole-circuit speed/parity."]}
    for n in sizes:
        base,drive,rewards,budget=learning_workload(n,STEPS,device)
        for mode in modes:
            cfg,signal=condition(base,rewards,budget,mode)
            reference=_ref(cfg)(drive,modulator=signal)
            act=activity(cfg,reference,STEPS)
            _sync(device);start=time.perf_counter()
            a,ac=prepared(cfg,"dense")
            _sync(device);a_time=time.perf_counter()-start
            _sync(device);start=time.perf_counter()
            b,bc=prepared(cfg,"degree_bucket")
            _sync(device);b_time=time.perf_counter()-start
            layout=layout_stats(b._groups,b._degree_buckets)
            for chunk in chunks:
                pa=parity(cfg,reference,ac,drive,signal,chunk)
                pb=parity(cfg,reference,bc,drive,signal,chunk)
                old=_measure(ac,drive,signal,chunk,runs)
                new=_measure(bc,drive,signal,chunk,runs)
                report["rows"].append({"neurons":n,"mode":mode,"chunk":chunk,"layout":layout,"activity":act,
                    "baseline_preparation_seconds":a_time,"candidate_preparation_seconds":b_time,
                    "baseline_parity":pa,"candidate_parity":pb,"baseline":old,"candidate":new,
                    "baseline_steps_s":STEPS/old["median_seconds"],"candidate_steps_s":STEPS/new["median_seconds"],
                    "speedup":old["median_seconds"]/new["median_seconds"]})
            del a,b,ac,bc,reference
    return report


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--device",choices=("cpu","mps","cuda"),required=True)
    p.add_argument("--sizes",nargs="+",type=int,default=(4096,65536))
    p.add_argument("--modes",nargs="+",default=("fixed","competitive"))
    p.add_argument("--chunks",nargs="+",type=int,default=(8,16))
    p.add_argument("--runs",type=int,default=3)
    p.add_argument("--threads",type=int,default=2)
    p.add_argument("--output",type=Path,required=True)
    a=p.parse_args()
    if not 1<=a.threads<=8: p.error("invalid threads")
    torch.set_num_threads(a.threads)
    r=run(torch.device(a.device),sizes=a.sizes,modes=a.modes,chunks=a.chunks,runs=a.runs)
    a.output.parent.mkdir(parents=True,exist_ok=True)
    result=json.dumps(r,indent=2,allow_nan=False)
    a.output.write_text(result+"\n")
    print(result)

if __name__=="__main__":
    main()
