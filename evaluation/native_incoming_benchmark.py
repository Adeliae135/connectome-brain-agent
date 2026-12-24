"""Matched full recurrent CPU/CUDA native incoming benchmark."""
from __future__ import annotations
import argparse
import json
import math
from pathlib import Path
import statistics
import time
import torch

from core.prepared_heterogeneous_circuit import PreparedFixedCircuit
from evaluation.native_incoming_circuit import NativeIncomingFixedCircuit
from evaluation.metal_incoming_benchmark import adapter,threshold_check
from evaluation.heterogeneous_circuit_benchmark import _sync
from evaluation.heterogeneous_learning_benchmark import learning_workload,condition
from evaluation.heterogeneous_learning_scaling import _ref,_stream
from evaluation.heterogeneous_realtime_profile import activity,parity
from evaluation.fused_active_projection_benchmark import sparse_drive
from evaluation.matched_neural_step_benchmark import _metadata

STEPS=64


@torch.no_grad()
def run(device,*,sizes=(4096,65536),chunks=(8,16,64),runs=4):
    if device.type not in ("cpu","cuda") or device.type=="cuda" and not torch.cuda.is_available():
        raise RuntimeError("actual requested CPU/CUDA required")
    if not sizes or len(sizes)>2 or len(set(sizes))!=len(sizes) or any(
            type(n) is not int or not 1<=n<=65536 for n in sizes):
        raise ValueError("invalid sizes")
    if not chunks or len(set(chunks))!=len(chunks) or any(c not in (8,16,64) for c in chunks):
        raise ValueError("invalid chunks")
    if type(runs) is not int or not 1<=runs<=6:
        raise ValueError("invalid runs")
    report={"benchmark_kind":"native_incoming_cpu_cuda_full_v1","environment":_metadata(device),
            "rows":[],"threshold":{},"limitations":[
                "Fixed-weight batch-one FP32 full trace and native checkpoint with unchanged dt.",
                "CPU native parallel target loop or CUDA native host launch loop, no fallback.",
                "Incoming CSR and packed SELL use original group order; all edges visited per step.",
                "Native build/construction excluded from matched warm timing and separately measured.",
                "Near-threshold and full reference gates must pass before reporting warm speed.",
                "Synthetic circuit, not cognition or learned behavior."]}
    if device.type=="cuda":
        report["environment"]["cuda_device_name"]=torch.cuda.get_device_name(device)
    for n in sizes:
        cfg,stress,reward,budget=learning_workload(n,STEPS,device)
        cfg,_=condition(cfg,reward,budget,"fixed")
        _sync(device);t=time.perf_counter()
        native=NativeIncomingFixedCircuit(cfg,layout='csr')
        sell=NativeIncomingFixedCircuit(cfg,layout='sell')
        _sync(device);construct_seconds=time.perf_counter()-t
        dense=PreparedFixedCircuit(cfg)
        models={"dense":dense,
                "active":PreparedFixedCircuit(cfg,projection_mode="fused_active_csr_i32"),
                "compiled_precise":PreparedFixedCircuit(cfg,projection_mode="fused_dense",dynamics_mode="compiled_precise"),
                "csr_native":native,"sell_native":sell}
        report["threshold"][str(n)]={"csr_native":threshold_check(cfg,native,dense),"sell_native":threshold_check(cfg,sell,dense)}
        fns={k:adapter(c) for k,c in models.items()}
        for regime in ("sparse","stress"):
            drive=sparse_drive(stress) if regime=="sparse" else stress
            ref=_ref(cfg)(drive)
            act=activity(cfg,ref,STEPS)
            for chunk in chunks:
                checks={k:parity(cfg,ref,fn,drive,None,chunk) for k,fn in fns.items()}
                if any(c.last_native_dispatches!=chunk+1 or c.last_native_host_calls!=1 for c in (native,sell)):
                    raise AssertionError("native launch invocation not witnessed")
                before=models["compiled_precise"].dynamics_backend_compile_calls
                if before<1:
                    raise AssertionError("compiled baseline not invoked")
                samples={k:[] for k in fns}
                for rep in range(runs):
                    order=tuple(fns) if rep%2==0 else tuple(reversed(fns))
                    for k in order:
                        _sync(device);t=time.perf_counter()
                        out=_stream(fns[k],drive,None,chunk)
                        _sync(device);elapsed=time.perf_counter()-t
                        del out
                        if not math.isfinite(elapsed) or elapsed<=0:
                            raise AssertionError("invalid warm timing")
                        samples[k].append(elapsed)
                if models["compiled_precise"].dynamics_backend_compile_calls!=before:
                    raise AssertionError("compiled baseline recompiled in timing")
                timing={k:{"samples_seconds":v,"median_seconds":statistics.median(v),
                            "steps_s":STEPS/statistics.median(v)} for k,v in samples.items()}
                report["rows"].append({"neurons":n,"edges":cfg.connectivity.edge_count,
                    "chunk":chunk,"activity_regime":regime,"activity":act,"parity":checks,
                    "native_host_calls_per_chunk":native.last_native_host_calls,
                    "native_dispatches_per_chunk":native.last_native_dispatches,
                    "native_constructor_seconds":construct_seconds,"timing":timing,
                    "native_vs_best":max(timing[k]["steps_s"] for k in ("csr_native","sell_native"))/max(v["steps_s"] for k,v in timing.items() if not k.endswith("_native")),
                    "sell_vs_csr":timing["sell_native"]["steps_s"]/timing["csr_native"]["steps_s"],
                    "layout_bytes":{"csr_native":sum(t.numel()*t.element_size() for t in native._incoming),
                                    "sell_native":sum(t.numel()*t.element_size() for t in sell._incoming)}})
            del ref
    return report


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--device",choices=("cpu","cuda"),required=True)
    p.add_argument("--output",type=Path,required=True)
    a=p.parse_args()
    torch.set_num_threads(2)
    result=run(torch.device(a.device))
    a.output.parent.mkdir(parents=True,exist_ok=True)
    rendered=json.dumps(result,indent=2,allow_nan=False)+"\n"
    a.output.write_text(rendered,encoding="utf-8")
    print(rendered)


if __name__=="__main__":
    main()
