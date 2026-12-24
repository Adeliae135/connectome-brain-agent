"""Bounded full-circuit scaling comparison, not task accuracy."""
from __future__ import annotations
import argparse
import gc
import json
import math
from pathlib import Path
import time
import torch
from core.delayed_pair_stdp import MAX_PLASTICITY_ELEMENTS

from evaluation.fused_active_projection_benchmark import prepare,layout_bytes,sparse_drive
from evaluation.heterogeneous_circuit_benchmark import DT_MS,SEED,_sync,psutil
from evaluation.heterogeneous_learning_benchmark import learning_workload,condition
from evaluation.heterogeneous_learning_scaling import _measure,_ref
from evaluation.heterogeneous_realtime_profile import activity,parity
from evaluation.matched_neural_step_benchmark import _metadata

STEPS,CHUNK=16,8
MODES=("dense","fused_active_csr_i32")
MAX_NEURONS=262144
MIB=1024**2


def rule_plan(n,rules):
    # Existing native reference guard: batch=1, three edge arrays, post
    # trace and four delay slots. Do not raise or bypass the core limit.
    elements=3*(n*16)+n+4*n
    blocked={"competitive":{"required_elements":elements,"limit_elements":MAX_PLASTICITY_ELEMENTS,
                            "reason":"existing_reference_eligibility_element_limit"}} if "competitive" in rules and elements>MAX_PLASTICITY_ELEMENTS else {}
    return tuple(m for m in rules if m not in blocked),blocked


def preflight(n,device):
    # Conservative preallocation planning thresholds, not measured usage.
    if psutil is None:
        return {"status":"memory_preflight_unavailable"}
    ram=psutil.virtual_memory()
    host_min=max(512*MIB,n*14000)
    r={"host_available_bytes":int(ram.available),"host_planning_min_bytes":host_min,
       "host_total_bytes":int(ram.total),"mps_recommended_bytes":None,
       "mps_driver_before_bytes":None,"mps_planning_min_bytes":None}
    ok=ram.available>=host_min
    if device.type=="mps":
        recommended=torch.mps.recommended_max_memory()
        allocated=torch.mps.driver_allocated_memory()
        needed=max(256*MIB,n*6000)
        r.update(mps_recommended_bytes=int(recommended),mps_driver_before_bytes=int(allocated),
                 mps_planning_min_bytes=needed)
        ok=ok and recommended-allocated>=needed
    return {**r,"status":"ready" if ok else "insufficient_planning_headroom"}


def cleanup(device):
    gc.collect()
    _sync(device)
    if device.type=="mps": torch.mps.empty_cache()
    elif device.type=="cuda": torch.cuda.empty_cache()


def variant(cfg,drive,signal,mode,runs):
    device=drive.device
    reference=_ref(cfg)(drive,modulator=signal)
    act=activity(cfg,reference,STEPS)
    if cfg.plasticity_parameters is not None:
        delta=(reference.final_state.plasticity.weights_nS-cfg.connectivity.weights_nS).abs()
        if torch.any(delta[:,cfg.connectivity.is_inhibitory]!=0):
            raise AssertionError("reference inhibitory weights changed")
        act["changed_batch_edges"]=int(delta.count_nonzero())
        del delta
    _sync(device)
    started=time.perf_counter()
    circuit,call=prepare(cfg,mode)
    _sync(device)
    prep=time.perf_counter()-started
    check=parity(cfg,reference,call,drive,signal,CHUNK)
    del reference
    cleanup(device)
    # No reference trace/state retained during these timed and memory runs.
    timed=_measure(call,drive,signal,CHUNK,runs)
    if not math.isfinite(timed["median_seconds"]) or timed["median_seconds"]<=0:
        raise AssertionError("invalid measured time")
    if mode=="fused_active_csr_i32":
        if not all(t.dtype==torch.int32 for t in (circuit._fused_index,circuit._global_order,circuit._global_ptr)):
            raise AssertionError("compact mode did not execute int32 layout")
    r={"parity":check,"timing":timed,"steps_s":STEPS/timed["median_seconds"],
       "layout_bytes":layout_bytes(circuit),"preparation_seconds":prep}
    del circuit,call
    cleanup(device)
    return act,r


def run(device,*,size=65536,rules=("fixed","competitive"),activities=("sparse","stress"),runs=2):
    if type(size) is not int or not 1<=size<=MAX_NEURONS:
        raise ValueError("size outside bounded scale")
    if not rules or len(rules)!=len(set(rules)) or any(x not in ("fixed","competitive") for x in rules):
        raise ValueError("invalid rules")
    if not activities or len(activities)!=len(set(activities)) or any(x not in ("sparse","stress") for x in activities):
        raise ValueError("invalid activity")
    if type(runs) is not int or not 1<=runs<=3: raise ValueError("invalid runs")
    if device.type not in ("cpu","mps","cuda"):
        raise ValueError("invalid device")
    if (device.type=="mps" and not torch.backends.mps.is_available()) or (device.type=="cuda" and not torch.cuda.is_available()):
        raise RuntimeError("requested accelerator unavailable; no fallback")
    if device.type=="cuda":
        raise ValueError("this bounded scale experiment is CPU/MPS only")
    executable,blocked=rule_plan(size,rules)
    report={"benchmark_kind":"large_circuit_projection_scaling_v1","environment":_metadata(device),
            "config":{"neurons":size,"edges":size*16,"steps":STEPS,"chunk":CHUNK,"dt_ms":DT_MS,
                      "seed":SEED,"batch":1,"dtype":"float32","rules":list(rules),"activities":list(activities),"runs":runs},
            "preflight":preflight(size,device),"rows":[],"blocked_rules":blocked,
            "limitations":["Synthetic graphs, independent deterministic seeds by size, not biological fidelity or cognitive accuracy.",
                           "Each size runs in its own process in CI; preparation and reference parity excluded from timings.",
                           "RSS sampled separately, includes runtime and config; MPS live allocated is not peak/device power.",
                           "Layout/checkpoint/trace tensor bytes are separate logical counts, not total memory.",
                           "Preflight is conservative planning, not an upper bound on runtime memory. No CPU fallback."]}
    if report["preflight"]["status"]!="ready":
        report["status"]=report["preflight"]["status"]
        return report
    if not executable:
        report["status"]="reference_element_limit"
        return report
    begin=time.perf_counter()
    base,stress,rewards,budget=learning_workload(size,STEPS,device)
    _sync(device)
    report["workload_seconds"]=time.perf_counter()-begin
    assert base.connectivity.edge_count==size*16
    assert max(base.delay_steps)==4
    for ri,rule in enumerate(executable):
        cfg,signal=condition(base,rewards,budget,rule)
        for ai,regime in enumerate(activities):
            drive=sparse_drive(stress) if regime=="sparse" else stress
            results={}
            known=None
            # Balance sequential first/second timing position across conditions.
            order=MODES if (ri+ai)%2==0 else tuple(reversed(MODES))
            for mode in order:
                act,result=variant(cfg,drive,signal,mode,runs)
                if known is not None and act!=known:
                    raise AssertionError("identical reference activity changed")
                known=act
                results[mode]=result
            a,b=results["dense"],results["fused_active_csr_i32"]
            assert a["parity"]["checkpoint_tensor_bytes"]==b["parity"]["checkpoint_tensor_bytes"]
            report["rows"].append({"neurons":size,"edges":size*16,"rule":rule,"activity_regime":regime,
                 "activity":known,"measurement_order":list(order),"variants":results,
                 "compact_vs_dense":b["steps_s"]/a["steps_s"]})
            del drive
            cleanup(device)
        del cfg,signal
    report["status"]="measured"
    return report


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--device",choices=("cpu","mps"),required=True)
    p.add_argument("--size",type=int,required=True)
    p.add_argument("--runs",type=int,default=2)
    p.add_argument("--threads",type=int,default=2)
    p.add_argument("--output",type=Path,required=True)
    a=p.parse_args()
    if not 1<=a.threads<=8: p.error("invalid threads")
    torch.set_num_threads(a.threads)
    r=run(torch.device(a.device),size=a.size,runs=a.runs)
    a.output.parent.mkdir(parents=True,exist_ok=True)
    out=json.dumps(r,indent=2,allow_nan=False)
    a.output.write_text(out+"\n",encoding="utf-8")
    print(out)


if __name__=="__main__":
    main()
