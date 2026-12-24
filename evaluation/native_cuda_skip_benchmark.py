"""Native CUDA inactive-event weight load elision with full traces."""
from __future__ import annotations
import argparse
import json
import math
from pathlib import Path
import statistics
import time
import torch

from core.prepared_heterogeneous_circuit import PreparedFixedCircuit
from core.heterogeneous_adex_circuit import HeterogeneousCircuitState
from evaluation.native_incoming_circuit import NativeByteIncomingFixedCircuit,NativeSkipInactiveFixedCircuit
from evaluation.metal_byte_sell_benchmark import check_streaming
from evaluation.metal_incoming_benchmark import threshold_check,adapter
from evaluation.heterogeneous_circuit_benchmark import _sync,_assert_sections
from evaluation.heterogeneous_learning_benchmark import learning_workload,condition
from evaluation.heterogeneous_learning_scaling import _stream
from evaluation.fused_active_projection_benchmark import sparse_drive
from evaluation.matched_neural_step_benchmark import _metadata

STEPS=512
FIELDS=("voltage_mV","adaptation_pA","excitatory_current_pA","inhibitory_current_pA")


def preflight(n,chunk,device,*,reference_chunk=32):
    import psutil
    available_host=int(psutil.virtual_memory().available)
    free,total=torch.cuda.mem_get_info(device)
    reclaimable=max(0,torch.cuda.memory_reserved(device)-torch.cuda.memory_allocated(device))
    available_cuda=int(free)+int(reclaimable)
    estimate=2*(n*chunk*25+n*reference_chunk*25)+128*1024**2
    return {"allowed":available_host>=estimate and available_cuda>=estimate,
            "estimated_headroom_required_bytes":estimate,
            "host_available_bytes":available_host,"cuda_remaining_bytes":available_cuda,
            "cuda_total_bytes":int(total)}


@torch.no_grad()
def run(device,*,sizes=(4096,65536),chunks=(256,512),runs=3):
    if device.type!="cuda" or not torch.cuda.is_available():
        raise RuntimeError("actual CUDA required")
    if not sizes or len(sizes)>2 or len(set(sizes))!=len(sizes) or any(
            type(n) is not int or not 1<=n<=65536 for n in sizes):
        raise ValueError("invalid sizes")
    if not chunks or len(set(chunks))!=len(chunks) or any(c not in (256,512) for c in chunks):
        raise ValueError("invalid chunks")
    if type(runs) is not int or not 1<=runs<=4:
        raise ValueError("invalid runs")
    report={"benchmark_kind":"native_cuda_skip_inactive_extended_chunks_v1","environment":_metadata(device),
            "rows":[],"skipped":[],"threshold":{},"limitations":[
                "Full traces, native checkpoints, fixed FP32 batch-one, same dt and substeps.",
                "Same byte history; only absent-event weight loads and zero products omitted, active multiplication and group ordering intact.",
                "Larger chunks amortize boundary work while increasing trace memory and latency.",
                "Bounded 32-step dense reference streaming checks every trace value and checkpoint.",
                "Memory headroom is conservative estimate, not allocator peak or hardware capacity.",
                "No default change or cognition claim."]}
    report["environment"]["cuda_device_name"]=torch.cuda.get_device_name(device)
    for n in sizes:
        cfg,stress,reward,budget=learning_workload(n,STEPS,device)
        cfg,_=condition(cfg,reward,budget,"fixed")
        dense=PreparedFixedCircuit(cfg)
        stock=PreparedFixedCircuit(cfg,projection_mode="fused_dense",dynamics_mode="compiled_precise")
        native={f"{layout}_{kind}":cls(cfg,layout=layout)
                for layout in ("csr","sell") for kind,cls in (
                    ("byte",NativeByteIncomingFixedCircuit),("skip",NativeSkipInactiveFixedCircuit))}
        report["threshold"][str(n)]={k:threshold_check(cfg,c,dense) for k,c in native.items()}
        models={"compiled_precise":stock,**native}
        fns={k:adapter(c) for k,c in models.items()}
        for regime in ("sparse","stress"):
            drive=sparse_drive(stress) if regime=="sparse" else stress
            for chunk in chunks:
                memory=preflight(n,chunk,device)
                if not memory["allowed"]:
                    report["skipped"].append({"neurons":n,"chunk":chunk,"activity_regime":regime,
                        "reason":"insufficient_measured_headroom","memory":memory})
                    continue
                checks={k:check_streaming(cfg,dense,c,drive,chunk) for k,c in models.items()}
                for layout in ("csr","sell"):
                    old=native[f"{layout}_byte"];byte=native[f"{layout}_skip"]
                    assert old.last_spike_history_bytes==byte.last_spike_history_bytes==n*chunk
                    assert old.last_native_dispatches==byte.last_native_dispatches==chunk+1
                    assert old.last_native_host_calls==byte.last_native_host_calls==1
                before=stock.dynamics_backend_compile_calls
                if before<1:
                    raise AssertionError("compiled baseline not invoked")
                times={k:[] for k in fns}
                for rep in range(runs):
                    order=tuple(fns) if rep%2==0 else tuple(reversed(fns))
                    for k in order:
                        _sync(device);t=time.perf_counter()
                        out=_stream(fns[k],drive,None,chunk)
                        _sync(device);elapsed=time.perf_counter()-t
                        del out
                        if not math.isfinite(elapsed) or elapsed<=0:
                            raise AssertionError("invalid timing")
                        times[k].append(elapsed)
                if stock.dynamics_backend_compile_calls!=before:
                    raise AssertionError("compiled baseline recompiled")
                timing={k:{"samples_seconds":v,"median_seconds":statistics.median(v),
                            "steps_s":STEPS/statistics.median(v)} for k,v in times.items()}
                best=max(native,key=lambda k:timing[k]["steps_s"])
                report["rows"].append({"neurons":n,"edges":cfg.connectivity.edge_count,
                    "activity_regime":regime,"chunk":chunk,"memory_preflight":memory,
                    "full_trace_logical_bytes":chunk*n*17,"byte_history_bytes":old.last_spike_history_bytes,
                    "skip_history_bytes":byte.last_spike_history_bytes,
                    "native_dispatches_per_chunk":chunk+1,"native_host_calls_per_chunk":1,
                    "parity":checks,"timing":timing,"best_native":best,
                    "csr_skip_vs_byte":timing["csr_skip"]["steps_s"]/timing["csr_byte"]["steps_s"],
                    "sell_skip_vs_byte":timing["sell_skip"]["steps_s"]/timing["sell_byte"]["steps_s"],
                    "best_native_vs_compiled":timing[best]["steps_s"]/timing["compiled_precise"]["steps_s"]})
            # Release cached allocator blocks between activity regimes only,
            # never inside timed samples.
            torch.cuda.empty_cache()
    return report


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output",type=Path,required=True)
    args=p.parse_args()
    torch.set_num_threads(2)
    report=run(torch.device("cuda"))
    args.output.parent.mkdir(parents=True,exist_ok=True)
    out=json.dumps(report,indent=2,allow_nan=False)+"\n"
    args.output.write_text(out,encoding="utf-8")
    print(out)


if __name__=="__main__":
    main()
