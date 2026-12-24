"""Scaled CUDA full-trace launch-size evaluation on actual free GPU."""
from __future__ import annotations
import argparse
import gc
import json
import math
from pathlib import Path
import statistics
import time

import psutil
import torch

from core.prepared_heterogeneous_circuit import PreparedFixedCircuit
from evaluation.native_incoming_circuit import NativeSinglePassSellCircuit,NativeCudaBlockTunedSellCircuit
from evaluation.native_cuda_single_pass_benchmark import preflight
from evaluation.metal_byte_sell_benchmark import check_streaming
from evaluation.metal_incoming_benchmark import threshold_check,adapter
from evaluation.heterogeneous_circuit_benchmark import _sync
from evaluation.heterogeneous_learning_benchmark import learning_workload,condition
from evaluation.heterogeneous_learning_scaling import _stream
from evaluation.fused_active_projection_benchmark import sparse_drive
from evaluation.matched_neural_step_benchmark import _metadata

PLAN=((65536,1024,(512,1024)),(131072,512,(256,512)),(262144,512,(256,512)))
BLOCKS=(64,128,256)


def construction_preflight(n,steps,device):
    # Conservative headroom for graph/config clones and staging drive;
    # chunk preflight is repeated after construction before every condition.
    host=int(psutil.virtual_memory().available)
    free,total=torch.cuda.mem_get_info(device)
    reclaimable=max(0,torch.cuda.memory_reserved(device)-torch.cuda.memory_allocated(device))
    host_estimate=n*steps*12+n*16*128+n*256+256*1024**2
    cuda_estimate=n*steps*4+n*16*64+n*128+256*1024**2
    return {"allowed":host>=host_estimate and int(free)+int(reclaimable)>=cuda_estimate,
            "host_available_bytes":host,"host_estimate_bytes":host_estimate,
            "cuda_available_bytes":int(free)+int(reclaimable),"cuda_estimate_bytes":cuda_estimate,
            "cuda_total_bytes":int(total)}


@torch.no_grad()
def run(device,*,sizes=(65536,131072,262144)):
    if device.type!="cuda" or not torch.cuda.is_available():
        raise RuntimeError("actual CUDA required")
    if not sizes or len(set(sizes))!=len(sizes) or any(n not in (65536,131072,262144) for n in sizes):
        raise ValueError("unsupported sizes")
    report={"benchmark_kind":"native_cuda_scaled_block_tuning_v1","environment":_metadata(device),
        "rows":[],"skipped":[],"construction":{},"threshold":{},
        "limitations":["Fixed FP32 batch-one full analog trace, same dt and substeps.",
            "All variants use same packed group traversal and data; only thread-block sizes differ.",
            "One dense reference validation per row; each tuned variant compared exactly against independently checked native baseline.",
            "Conservative memory preflight can skip unsafe workloads; no estimates reported as timings.",
            "Larger circuit horizon 512 vs 1024 at 65K; compare only identical workload/horizon/chunk.",
            "No default or learning/cognition claim."]}
    report["environment"]["cuda_device_name"]=torch.cuda.get_device_name(device)
    for n,steps,chunks in PLAN:
        if n not in sizes:continue
        mem=construction_preflight(n,steps,device)
        report["construction"][str(n)]=mem
        if not mem["allowed"]:
            for regime in ("sparse","stress"):
                for chunk in chunks:report["skipped"].append({"neurons":n,"steps":steps,"chunk":chunk,
                    "activity_regime":regime,"reason":"insufficient_construction_headroom","memory":mem})
            continue
        cfg,stress,reward,budget=learning_workload(n,steps,device)
        cfg,_=condition(cfg,reward,budget,"fixed")
        dense=PreparedFixedCircuit(cfg)
        base=NativeSinglePassSellCircuit(cfg)
        tuned=NativeCudaBlockTunedSellCircuit(cfg)
        th={"base":threshold_check(cfg,base,dense)}
        for block in BLOCKS:
            tuned.set_block_size(block)
            th[str(block)]=threshold_check(cfg,tuned,dense)
        report["threshold"][str(n)]=th
        fbase=adapter(base);ftuned=adapter(tuned)
        for regime in ("sparse","stress"):
            drive=sparse_drive(stress) if regime=="sparse" else stress
            for chunk in chunks:
                mem=preflight(n,chunk,device)
                if not mem["allowed"]:
                    report["skipped"].append({"neurons":n,"steps":steps,"chunk":chunk,
                        "activity_regime":regime,"reason":"insufficient_measured_headroom","memory":mem});continue
                checks={"base":check_streaming(cfg,dense,base,drive,chunk)}
                # The base becomes a short-chunk reference for tuned checks;
                # read its full-chunk metrics now, before those calls.
                assert base.last_spike_history_bytes==n*chunk
                assert base.last_native_dispatches==chunk+1 and base.last_native_host_calls==1
                for block in BLOCKS:
                    tuned.set_block_size(block)
                    checks[str(block)]=check_streaming(cfg,base,tuned,drive,chunk,reference_chunk=32)
                    if any(checks[str(block)]["max_abs_trace_errors"].values()):
                        raise AssertionError("non-exact tuned native trace")
                    assert tuned.last_spike_history_bytes==n*chunk
                    assert tuned.last_native_dispatches==chunk+1 and tuned.last_native_host_calls==1
                samples={k:[] for k in ("base","64","128","256")}
                for rep in range(3):
                    for k in tuple(samples) if rep%2==0 else tuple(reversed(samples)):
                        if k!="base":tuned.set_block_size(int(k))
                        _sync(device);start=time.perf_counter()
                        out=_stream(fbase if k=="base" else ftuned,drive,None,chunk)
                        _sync(device);elapsed=time.perf_counter()-start;del out
                        assert math.isfinite(elapsed) and elapsed>0
                        samples[k].append(elapsed)
                times={k:{"samples_seconds":v,"median_seconds":statistics.median(v),
                    "steps_s":steps/statistics.median(v),"neuron_steps_s":n*steps/statistics.median(v)}
                    for k,v in samples.items()}
                best=max(times,key=lambda k:times[k]["steps_s"])
                report["rows"].append({"neurons":n,"edges":cfg.connectivity.edge_count,"steps":steps,
                    "chunk":chunk,"activity_regime":regime,"memory_preflight":mem,
                    "native_spike_history_bytes":n*chunk,"full_trace_logical_bytes":n*chunk*17,
                    "native_dispatches_per_chunk":chunk+1,"native_host_calls_per_chunk":1,
                    "parity":checks,"timing":times,"best":best,
                    "best_vs_base":times[best]["steps_s"]/times["base"]["steps_s"]})
            del drive
            torch.cuda.empty_cache()
        del cfg,stress,reward,budget,dense,base,tuned,fbase,ftuned
        gc.collect();torch.cuda.empty_cache()
    return report


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output",type=Path,required=True)
    args=p.parse_args();torch.set_num_threads(2)
    result=run(torch.device("cuda"))
    args.output.parent.mkdir(parents=True,exist_ok=True)
    out=json.dumps(result,indent=2,allow_nan=False)+"\n"
    args.output.write_text(out,encoding="utf-8");print(out)


if __name__=="__main__":
    main()
