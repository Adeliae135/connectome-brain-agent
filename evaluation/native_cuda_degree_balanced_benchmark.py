"""CUDA degree-balanced window-local SELL full-trace evaluation."""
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
from evaluation.native_incoming_circuit import NativeSinglePassSellCircuit,NativeCudaDegreeBalancedCircuit
from evaluation.native_cuda_single_pass_benchmark import preflight
from evaluation.metal_byte_sell_benchmark import check_streaming
from evaluation.metal_incoming_benchmark import threshold_check,adapter
from evaluation.heterogeneous_circuit_benchmark import _sync
from evaluation.heterogeneous_learning_benchmark import learning_workload,condition
from evaluation.heterogeneous_learning_scaling import _stream
from evaluation.fused_active_projection_benchmark import sparse_drive
from evaluation.matched_neural_step_benchmark import _metadata

from evaluation.native_cuda_scaled_shard import PLAN,select_plan,write_report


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
def run(device,*,sizes=(65536,131072,262144),regimes=('sparse','stress'),chunk_filter=None,progress=None):
    if device.type!="cuda" or not torch.cuda.is_available():
        raise RuntimeError("actual CUDA required")
    selected=select_plan(sizes,regimes,chunk_filter)
    report={"benchmark_kind":"native_cuda_degree_balanced_v1","environment":_metadata(device),
        "rows":[],"skipped":[],"construction":{},"threshold":{}, "status":"in_progress",
        "selected_conditions":[{"neurons":n,"steps":s,"chunk":c,"activity_regime":r} for n,s,c,r in selected],
        "limitations":["Fixed FP32 batch-one full analog trace, same dt and substeps.",
            "Window-local stable target degree sorting; canonical state/source/spike/checkpoint IDs unchanged.",
            "One dense reference validation per row; candidate compared exactly against independently checked native baseline.",
            "Conservative memory preflight can skip unsafe workloads; no estimates reported as timings.",
            "Larger circuit horizon 512 vs 1024 at 65K; compare only identical workload/horizon/chunk.",
            "No default or learning/cognition claim."]}
    report["environment"]["cuda_device_name"]=torch.cuda.get_device_name(device)
    def publish():
        if progress is not None:
            progress(report)
    publish()
    for n,steps,chunks in PLAN:
        if n not in sizes:continue
        if chunk_filter is not None: chunks=(chunk_filter,)
        print(f"BEGIN size={n} steps={steps}",flush=True)
        mem=construction_preflight(n,steps,device)
        report["construction"][str(n)]=mem
        if not mem["allowed"]:
            for regime in regimes:
                for chunk in chunks:report["skipped"].append({"neurons":n,"steps":steps,"chunk":chunk,
                    "activity_regime":regime,"reason":"insufficient_construction_headroom","memory":mem})
            publish()
            continue
        cfg,stress,reward,budget=learning_workload(n,steps,device)
        cfg,_=condition(cfg,reward,budget,"fixed")
        dense=PreparedFixedCircuit(cfg)
        base=NativeSinglePassSellCircuit(cfg)
        candidate=NativeCudaDegreeBalancedCircuit(cfg,window=256)
        th={"base":threshold_check(cfg,base,dense),"degree_balanced":threshold_check(cfg,candidate,dense)}
        report["threshold"][str(n)]=th
        publish()
        fbase=adapter(base);fcandidate=adapter(candidate)
        for regime in regimes:
            drive=sparse_drive(stress) if regime=="sparse" else stress
            for chunk in chunks:
                print(f"BEGIN row size={n} chunk={chunk} regime={regime}",flush=True)
                mem=preflight(n,chunk,device)
                map_bytes=2*n*4
                mem["additional_permutation_bytes"]=map_bytes
                mem["allowed"]=bool(mem["allowed"] and mem["cuda_remaining_bytes"]>=mem["estimated_headroom_required_bytes"]+map_bytes)
                if not mem["allowed"]:
                    report["skipped"].append({"neurons":n,"steps":steps,"chunk":chunk,
                        "activity_regime":regime,"reason":"insufficient_measured_headroom","memory":mem})
                    publish();continue
                checks={"base":check_streaming(cfg,dense,base,drive,chunk)}
                # The base becomes a short-chunk reference for degree-balanced checks;
                # read its full-chunk metrics now, before those calls.
                assert base.last_spike_history_bytes==n*chunk
                assert base.last_native_dispatches==chunk+1 and base.last_native_host_calls==1
                print(f"PASSED dense reference size={n} chunk={chunk} regime={regime}",flush=True)
                checks["degree_balanced"]=check_streaming(cfg,base,candidate,drive,chunk,reference_chunk=32)
                if any(checks["degree_balanced"]["max_abs_trace_errors"].values()):
                    raise AssertionError("non-exact degree-balanced native trace")
                assert candidate.last_spike_history_bytes==n*chunk
                assert candidate.last_native_dispatches==chunk+1 and candidate.last_native_host_calls==1
                samples={k:[] for k in ("base","degree_balanced")}
                for rep in range(3):
                    for k in tuple(samples) if rep%2==0 else tuple(reversed(samples)):
                        _sync(device);start=time.perf_counter()
                        out=_stream(fbase if k=="base" else fcandidate,drive,None,chunk)
                        _sync(device);elapsed=time.perf_counter()-start;del out
                        assert math.isfinite(elapsed) and elapsed>0
                        samples[k].append(elapsed)
                times={k:{"samples_seconds":v,"median_seconds":statistics.median(v),
                    "steps_s":steps/statistics.median(v),"neuron_steps_s":n*steps/statistics.median(v)}
                    for k,v in samples.items()}
                best=max(times,key=lambda k:times[k]["steps_s"])
                report["rows"].append({"neurons":n,"edges":cfg.connectivity.edge_count,"steps":steps,
                    "chunk":chunk,"activity_regime":regime,"memory_preflight":mem,
                    "public_spike_history_bytes":n*chunk,"permutation_bytes":map_bytes,
                    "base_sell_slots":base._incoming[2].numel(),"balanced_sell_slots":candidate._incoming[2].numel(),
                    "sell_window":256,"full_trace_logical_bytes":n*chunk*17,
                    "native_dispatches_per_chunk":chunk+1,"native_host_calls_per_chunk":1,
                    "parity":checks,"timing":times,"best":best,
                    "best_vs_base":times[best]["steps_s"]/times["base"]["steps_s"],
                    "degree_balanced_vs_base":times["degree_balanced"]["steps_s"]/times["base"]["steps_s"]})
                publish()
                print(f"DONE size={n} chunk={chunk} regime={regime}",flush=True)
            del drive
            torch.cuda.empty_cache()
        del cfg,stress,reward,budget,dense,base,candidate,fbase,fcandidate
        gc.collect();torch.cuda.empty_cache()
    report["status"]="complete"
    publish()
    return report


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--size",type=int,required=True,choices=(65536,131072,262144))
    p.add_argument("--regime",required=True,choices=("sparse","stress"))
    p.add_argument("--chunk",type=int,required=True,choices=(256,512,1024))
    args=p.parse_args();torch.set_num_threads(2)
    args.output.parent.mkdir(parents=True,exist_ok=True)
    if args.output.exists():raise FileExistsError("refuse to overwrite measurement evidence")
    run(torch.device("cuda"),sizes=(args.size,),regimes=(args.regime,),chunk_filter=args.chunk,
        progress=lambda report:write_report(args.output,report))


if __name__=="__main__":
    main()
