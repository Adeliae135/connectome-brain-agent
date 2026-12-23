"""Matched reference vs range-based intermediate validation."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import torch
from core.prepared_heterogeneous_circuit import PreparedLearningCircuit
from evaluation.heterogeneous_learning_benchmark import learning_workload, condition
from evaluation.heterogeneous_learning_scaling import _ref, _measure
from evaluation.heterogeneous_realtime_profile import activity, parity, instrument, STEPS
from evaluation.matched_neural_step_benchmark import _metadata

SIZES=(4096,65536)
MODES=("pair","reward","competitive")
CHUNKS=(8,16)

def run(device,*,sizes=SIZES,modes=MODES,chunks=CHUNKS,runs=2,profile=True):
    if not sizes or len(sizes)>2 or len(set(sizes))!=len(sizes) or any(n<1 or n>65536 for n in sizes):
        raise ValueError("invalid sizes")
    if not modes or len(set(modes))!=len(modes) or any(m not in MODES for m in modes):
        raise ValueError("invalid modes")
    if not chunks or len(set(chunks))!=len(chunks) or any(c not in CHUNKS for c in chunks) or not 1<=runs<=3:
        raise ValueError("invalid chunks or repetitions")
    if (device.type=="cuda" and not torch.cuda.is_available()) or (device.type=="mps" and not torch.backends.mps.is_available()):
        raise RuntimeError("device unavailable; no fallback")
    report={"benchmark_kind":"learning_range_validation_v1","environment":_metadata(device),
            "config":{"sizes":list(sizes),"modes":list(modes),"chunks":list(chunks),"steps":STEPS,"dt_ms":.2,
                      "substeps":2,"batch":1,"edges_per_cell":16,"runs":runs},
            "rows":[],"limitations":["Same synthetic pulsed stress, not biological or cognitive performance.",
                  "Only intermediate finite/range checks changed; both full validation and checkpoint verification remain.",
                  "Separate host profiling, not accelerator kernel time. Timings from sequential matched runs may vary."]}
    if device.type=="cuda":
        report["environment"]["cuda_device_name"]=torch.cuda.get_device_name(device)
    for n in sizes:
        base,drive,rewards,budget=learning_workload(n,STEPS,device)
        for mode in modes:
            cfg,signal=condition(base,rewards,budget,mode)
            reference=_ref(cfg)(drive,modulator=signal)
            act=activity(cfg,reference,STEPS)
            a=PreparedLearningCircuit(cfg,validation_mode="reference").simulate
            b=PreparedLearningCircuit(cfg,validation_mode="range").simulate
            checks={c:{"reference":parity(cfg,reference,a,drive,signal,c),
                       "range":parity(cfg,reference,b,drive,signal,c)} for c in chunks}
            del reference
            for chunk in chunks:
                original=_measure(a,drive,signal,chunk,runs)
                candidate=_measure(b,drive,signal,chunk,runs)
                row={"neurons":n,"edges":cfg.connectivity.edge_count,"mode":mode,"chunk":chunk,
                     "activity":act,"parity":checks[chunk],"reference_timing":original,"range_timing":candidate,
                     "reference_steps_s":STEPS/original["median_seconds"],
                     "range_steps_s":STEPS/candidate["median_seconds"],
                     "speedup":original["median_seconds"]/candidate["median_seconds"]}
                if profile and chunk==8:
                    row["reference_profile"]=instrument(a,drive,signal,chunk)
                    row["range_profile"]=instrument(b,drive,signal,chunk)
                report["rows"].append(row)
    return report

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--device",choices=("cpu","cuda","mps"),required=True)
    p.add_argument("--sizes",nargs="+",type=int,default=SIZES)
    p.add_argument("--modes",nargs="+",choices=MODES,default=MODES)
    p.add_argument("--chunks",nargs="+",type=int,default=CHUNKS)
    p.add_argument("--runs",type=int,default=2)
    p.add_argument("--no-profile",action="store_true")
    p.add_argument("--output",type=Path,required=True)
    a=p.parse_args()
    torch.set_num_threads(2)
    d=run(torch.device(a.device),sizes=a.sizes,modes=a.modes,chunks=a.chunks,runs=a.runs,profile=not a.no_profile)
    a.output.parent.mkdir(parents=True,exist_ok=True)
    a.output.write_text(json.dumps(d,allow_nan=False,indent=2)+"\n")
    print(json.dumps(d,allow_nan=False))

if __name__=="__main__":
    main()
