"""Whole-circuit comparison of dense, per-group and globally fused active CSR."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import time
import torch
from core.prepared_heterogeneous_circuit import PreparedFixedCircuit,PreparedLearningCircuit
from evaluation.heterogeneous_circuit_benchmark import DT_MS,SEED,_sync
from evaluation.heterogeneous_learning_benchmark import learning_workload,condition
from evaluation.heterogeneous_learning_scaling import _measure,_ref
from evaluation.heterogeneous_realtime_profile import activity,parity
from evaluation.matched_neural_step_benchmark import _metadata

STEPS,CHUNK=16,8
MODES=("dense","active_csr","fused_active_csr")


def prepare(cfg,mode):
    if cfg.plasticity_parameters is None:
        c=PreparedFixedCircuit(cfg,projection_mode=mode)
        def call(current,*,initial_state=None,modulator=None):
            return c.simulate(current,initial_state=initial_state)
    else:
        c=PreparedLearningCircuit(cfg,projection_mode=mode)
        call=c.simulate
    return c,call


def layout_bytes(c):
    # Explicit projection indices/weights only, exclude shared configuration;
    # these owned tensors are independent, not an allocator peak.
    tensors=[t for g in c._groups for t in g[2:]]
    tensors.extend(t for pair in c._outgoing for t in pair)
    tensors.extend(t for t in (c._fused_index,c._global_order,c._global_ptr) if t is not None)
    return sum(t.numel()*t.element_size() for t in tensors)


def sparse_drive(drive):
    out=torch.full_like(drive,50.)
    for step in range(0,drive.shape[0],3):
        out[step,0,(step//3)%101::101]=100000.
    return out


def run(device,*,sizes=(4096,65536),rules=("fixed","competitive"),activities=("sparse","stress"),runs=2):
    if not sizes or len(sizes)>2 or len(set(sizes))!=len(sizes) or any(type(n) is not int or not 1<=n<=65536 for n in sizes):
        raise ValueError("invalid sizes")
    if not rules or len(set(rules))!=len(rules) or any(m not in ("fixed","competitive") for m in rules):
        raise ValueError("invalid rules")
    if not activities or len(set(activities))!=len(activities) or any(a not in ("sparse","stress") for a in activities):
        raise ValueError("invalid activity")
    if type(runs) is not int or not 1<=runs<=3: raise ValueError("invalid runs")
    if (device.type=="mps" and not torch.backends.mps.is_available()) or (device.type=="cuda" and not torch.cuda.is_available()):
        raise RuntimeError("requested accelerator unavailable")
    report={"benchmark_kind":"fused_active_projection_v1","environment":_metadata(device),
            "config":{"steps":STEPS,"chunk":CHUNK,"dt_ms":DT_MS,"seed":SEED,"batch":1,"dtype":"float32",
                      "edges_per_cell":16,"sizes":list(sizes),"rules":list(rules),"activities":list(activities),"runs":runs},
            "rows":[],"limitations":["Synthetic workload, not cognition or biological validation.",
             "Actual outgoing-edge counts measured untimed; only projection skips inactive edge visits, not learning trace state.",
             "Dynamic shape and host sizing remain. Fresh flat group buffer costs group_count*batch*neurons*dtype bytes.",
             "Layout tensor bytes exclude shared checkpoint/config and allocator overhead; live MPS allocation not peak.",
             "No default promotion before full parity and meaningful speed benefit."]}
    for n in sizes:
        base,stress,rewards,budget=learning_workload(n,STEPS,device)
        for rule in rules:
            cfg,signal=condition(base,rewards,budget,rule)
            for regime in activities:
                drive=sparse_drive(stress) if regime=="sparse" else stress
                reference=_ref(cfg)(drive,modulator=signal)
                act=activity(cfg,reference,STEPS)
                variants={}
                for mode in MODES:
                    _sync(device);begin=time.perf_counter()
                    c,call=prepare(cfg,mode)
                    _sync(device);prep=time.perf_counter()-begin
                    check=parity(cfg,reference,call,drive,signal,CHUNK)
                    timed=_measure(call,drive,signal,CHUNK,runs)
                    variants[mode]={"parity":check,"timing":timed,"steps_s":STEPS/timed["median_seconds"],
                                    "layout_bytes":layout_bytes(c),"preparation_seconds":prep}
                    del c,call
                report["rows"].append({"neurons":n,"rule":rule,"activity_regime":regime,"activity":act,
                                       "variants":variants,
                                       "fused_vs_dense":variants["dense"]["timing"]["median_seconds"]/variants["fused_active_csr"]["timing"]["median_seconds"],
                                       "fused_vs_active":variants["active_csr"]["timing"]["median_seconds"]/variants["fused_active_csr"]["timing"]["median_seconds"]})
    return report


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--device",choices=("cpu","mps","cuda"),required=True)
    p.add_argument("--sizes",nargs="+",type=int,default=(4096,65536))
    p.add_argument("--rules",nargs="+",default=("fixed","competitive"))
    p.add_argument("--activities",nargs="+",default=("sparse","stress"))
    p.add_argument("--runs",type=int,default=2)
    p.add_argument("--threads",type=int,default=2)
    p.add_argument("--output",type=Path,required=True)
    a=p.parse_args()
    if not 1<=a.threads<=8: p.error("invalid threads")
    torch.set_num_threads(a.threads)
    r=run(torch.device(a.device),sizes=a.sizes,rules=a.rules,activities=a.activities,runs=a.runs)
    a.output.parent.mkdir(parents=True,exist_ok=True)
    out=json.dumps(r,indent=2,allow_nan=False)
    a.output.write_text(out+"\n")
    print(out)

if __name__=="__main__":
    main()
