"""Matched native Metal CSR vs coalesced SELL with chunk amortization."""
from __future__ import annotations
import argparse
import json
import math
from pathlib import Path
import statistics
import time
import torch
from core.prepared_heterogeneous_circuit import PreparedFixedCircuit
from evaluation.metal_incoming_circuit import MetalIncomingFixedCircuit
from evaluation.metal_sell_circuit import MetalSellFixedCircuit
from evaluation.metal_incoming_benchmark import threshold_check,adapter
from evaluation.heterogeneous_circuit_benchmark import _sync
from evaluation.heterogeneous_learning_benchmark import learning_workload,condition
from evaluation.heterogeneous_learning_scaling import _ref,_stream
from evaluation.heterogeneous_realtime_profile import activity,parity
from evaluation.fused_active_projection_benchmark import sparse_drive
from evaluation.matched_neural_step_benchmark import _metadata

STEPS=64


@torch.no_grad()
def run(device,*,sizes=(4096,65536),chunks=(8,16,64),runs=4):
    if device.type!="mps" or not torch.backends.mps.is_available():
        raise RuntimeError("actual MPS required")
    if not sizes or len(sizes)>2 or len(set(sizes))!=len(sizes) or any(
            type(n) is not int or not 1<=n<=65536 for n in sizes):
        raise ValueError("invalid sizes")
    if not chunks or len(set(chunks))!=len(chunks) or any(c not in (8,16,64) for c in chunks):
        raise ValueError("invalid chunks")
    if type(runs) is not int or not 1<=runs<=6:
        raise ValueError("invalid runs")
    report={"benchmark_kind":"native_metal_sell_chunk_scaling_v1","environment":_metadata(device),
            "rows":[],"threshold":{},"limitations":[
                "Fixed-weight batch-one FP32 full trace and native checkpoint; dt fixed.",
                "SELL rank-major padded blocks and packed integer source/group; same numerical order.",
                "Longer chunks change boundary frequency, not numerical timestep.",
                "No default promotion without matched actual speed, thresholds, and integrity.",
                "Synthetic not actual brain or cognitive benchmark."]}
    for n in sizes:
        cfg,stress,reward,budget=learning_workload(n,STEPS,device)
        cfg,_=condition(cfg,reward,budget,"fixed")
        dense=PreparedFixedCircuit(cfg)
        csr=MetalIncomingFixedCircuit(cfg)
        sell=MetalSellFixedCircuit(cfg)
        models={"dense":dense,
                "active":PreparedFixedCircuit(cfg,projection_mode="fused_active_csr_i32"),
                "compiled_precise":PreparedFixedCircuit(cfg,projection_mode="fused_dense",dynamics_mode="compiled_precise"),
                "csr_native":csr,"sell_native":sell}
        report["threshold"][str(n)]={"csr_native":threshold_check(cfg,csr,dense),
                                       "sell_native":threshold_check(cfg,sell,dense)}
        layout={k:{"incoming_tensor_bytes":sum(t.numel()*t.element_size() for t in c._incoming),
                   "incoming_storage_slots":c._incoming[-1].numel()} for k,c in
                   (("csr_native",csr),("sell_native",sell))}
        fns={k:adapter(c) for k,c in models.items()}
        for regime in ("sparse","stress"):
            drive=sparse_drive(stress) if regime=="sparse" else stress
            ref=_ref(cfg)(drive)
            act=activity(cfg,ref,STEPS)
            for chunk in chunks:
                checks={k:parity(cfg,ref,fn,drive,None,chunk) for k,fn in fns.items()}
                assert csr.last_native_dispatches==sell.last_native_dispatches==chunk+1
                before=models["compiled_precise"].dynamics_backend_compile_calls
                if before<1:
                    raise AssertionError("compiled baseline not invoked")
                samples={k:[] for k in fns}
                for rep in range(runs):
                    # Rotate and reverse for order/thermal drift, each case
                    # compares identical stimuli on the same MPS runner.
                    order=list(fns)
                    order=order[rep%len(order):]+order[:rep%len(order)]
                    if rep%2:
                        order.reverse()
                    for k in order:
                        _sync(device);t=time.perf_counter()
                        state=_stream(fns[k],drive,None,chunk)
                        _sync(device);elapsed=time.perf_counter()-t
                        del state
                        if not math.isfinite(elapsed) or elapsed<=0:
                            raise AssertionError("invalid matched timing")
                        samples[k].append(elapsed)
                if models["compiled_precise"].dynamics_backend_compile_calls!=before:
                    raise AssertionError("baseline recompiled during matched timing")
                timing={k:{"samples_seconds":v,"median_seconds":statistics.median(v),
                            "steps_s":STEPS/statistics.median(v)} for k,v in samples.items()}
                report["rows"].append({"neurons":n,"edges":cfg.connectivity.edge_count,
                    "activity_regime":regime,"activity":act,"chunk":chunk,"parity":checks,
                    "native_dispatches_per_chunk":chunk+1,"layout":layout,"timing":timing,
                    "sell_vs_csr":timing["sell_native"]["steps_s"]/timing["csr_native"]["steps_s"],
                    "sell_vs_best_existing":timing["sell_native"]["steps_s"]/max(v["steps_s"] for k,v in timing.items() if k!="sell_native")})
            del ref
    return report


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output",type=Path,required=True)
    a=p.parse_args()
    torch.set_num_threads(2)
    output=run(torch.device("mps"))
    a.output.parent.mkdir(parents=True,exist_ok=True)
    rendered=json.dumps(output,allow_nan=False,indent=2)+"\n"
    a.output.write_text(rendered,encoding="utf-8")
    print(rendered)


if __name__=="__main__":
    main()
