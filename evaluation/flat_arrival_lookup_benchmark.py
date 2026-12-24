"""Matched complete eager recurrent benchmark for a flat native history gather."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import torch

from core.prepared_heterogeneous_circuit import PreparedLearningCircuit
from evaluation.heterogeneous_circuit_benchmark import DT_MS, SEED
from evaluation.heterogeneous_learning_benchmark import condition, learning_workload
from evaluation.heterogeneous_learning_scaling import _measure, _ref
from evaluation.heterogeneous_realtime_profile import activity, parity
from evaluation.matched_neural_step_benchmark import _metadata

STEPS=16


def run(device, *, sizes=(4096,65536), modes=("reward","competitive"), chunks=(8,16), runs=2):
    if not sizes or len(sizes)>2 or len(set(sizes))!=len(sizes) or any(
            type(n) is not int or not 1<=n<=65536 for n in sizes):
        raise ValueError("one or two unique sizes up to 65536")
    if not modes or len(modes)!=len(set(modes)) or any(m not in ("pair","reward","competitive") for m in modes):
        raise ValueError("invalid modes")
    if not chunks or len(chunks)!=len(set(chunks)) or any(c not in (8,16) for c in chunks):
        raise ValueError("invalid chunks")
    if type(runs) is not int or not 1<=runs<=3:
        raise ValueError("invalid runs")
    if (device.type=="mps" and not torch.backends.mps.is_available()) or (
            device.type=="cuda" and not torch.cuda.is_available()):
        raise RuntimeError("requested accelerator unavailable; no CPU fallback")
    report={"benchmark_kind":"flat_arrival_lookup_circuit_v1","environment":_metadata(device),
            "config":{"steps":STEPS,"dt_ms":DT_MS,"seed":SEED,"batch":1,"dtype":"float32",
                      "edges_per_cell":16,"substeps":2,"sizes":list(sizes),"modes":list(modes),
                      "chunks":list(chunks),"runs":runs},"rows":[],
            "limitations":["Synthetic workload, not cognition or biological fidelity.",
                           "Complete prepared eager runtime with checks, not isolated gather timing.",
                           "Flat index temporary is an O(batch*edges) int64 tensor; noncontiguous history reshape may copy.",
                           "RSS sampled separately; MPS live allocation is not peak.",
                           "No automatic default promotion; ordering and benchmark variability remain."]}
    for n in sizes:
        base,drive,rewards,budget=learning_workload(n,STEPS,device)
        for mode in modes:
            cfg,signal=condition(base,rewards,budget,mode)
            reference=_ref(cfg)(drive,modulator=signal)
            act=activity(cfg,reference,STEPS)
            for chunk in chunks:
                a=PreparedLearningCircuit(cfg)
                b=PreparedLearningCircuit(cfg,flat_history=True)
                pa=parity(cfg,reference,a.simulate,drive,signal,chunk)
                pb=parity(cfg,reference,b.simulate,drive,signal,chunk)
                old=_measure(a.simulate,drive,signal,chunk,runs)
                new=_measure(b.simulate,drive,signal,chunk,runs)
                report["rows"].append({"neurons":n,"edges":cfg.connectivity.edge_count,"mode":mode,
                    "chunk":chunk,"activity":act,"baseline_parity":pa,"candidate_parity":pb,
                    "baseline":old,"candidate":new,"baseline_steps_s":STEPS/old["median_seconds"],
                    "candidate_steps_s":STEPS/new["median_seconds"],
                    "speedup":old["median_seconds"]/new["median_seconds"],
                    "flat_index_bytes_batch1":cfg.connectivity.edge_count*8})
                del a,b
            del reference,cfg
    return report


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--device",choices=("cpu","mps","cuda"),required=True)
    p.add_argument("--sizes",nargs="+",type=int,default=(4096,65536))
    p.add_argument("--modes",nargs="+",choices=("pair","reward","competitive"),default=("reward","competitive"))
    p.add_argument("--chunks",nargs="+",type=int,default=(8,16))
    p.add_argument("--runs",type=int,default=2)
    p.add_argument("--threads",type=int,default=2)
    p.add_argument("--output",type=Path,required=True)
    a=p.parse_args()
    if not 1<=a.threads<=8:
        p.error("threads must be between 1 and 8")
    torch.set_num_threads(a.threads)
    report=run(torch.device(a.device),sizes=a.sizes,modes=a.modes,chunks=a.chunks,runs=a.runs)
    a.output.parent.mkdir(parents=True,exist_ok=True)
    output=json.dumps(report,indent=2,allow_nan=False)
    a.output.write_text(output+"\n",encoding="utf-8")
    print(output)


if __name__=="__main__":
    main()
