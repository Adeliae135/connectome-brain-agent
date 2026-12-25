"""Matched CUDA competitive learning throughput on bounded 256-, 512-, or 1024-step horizons."""
from __future__ import annotations
import argparse
import statistics
import time
from pathlib import Path
import torch
from core.prepared_heterogeneous_circuit import PreparedLearningCircuit
from evaluation.native_cuda_learning_chunk import NativeCudaChunkLearningCircuit
from evaluation.native_learning_long_chunk_plan import NEURONS,LARGE_NEURONS,STEPS,REPEATS,EXTENDED_STEPS,LONGER_STEPS,methods_for_steps,conditions,planning_bytes,expected_counts
from evaluation.native_cuda_learning_scale_benchmark import threshold
from evaluation.heterogeneous_learning_benchmark import learning_workload,condition
from evaluation.heterogeneous_learning_scaling import _check,_ref,_stream
from evaluation.heterogeneous_circuit_benchmark import _sync,psutil
from evaluation.matched_neural_step_benchmark import _metadata
from evaluation.native_cuda_scaled_shard import write_report


def preflight(device,steps=STEPS,neurons=NEURONS):
    p=planning_bytes(neurons,steps,max(methods_for_steps(steps).values()),neurons*16,4)
    if psutil is None:raise RuntimeError("host memory preflight unavailable")
    host=int(psutil.virtual_memory().available)
    free,total=torch.cuda.mem_get_info(device)
    reclaim=max(0,int(torch.cuda.memory_reserved(device)-torch.cuda.memory_allocated(device)))
    return dict(p,host_available_bytes=host,cuda_free_bytes=int(free),cuda_reclaimable_bytes=reclaim,
                cuda_total_bytes=int(total),allowed=p["state_allowed"] and host>=p["host_estimate_bytes"]
                and int(free)+reclaim>=p["device_estimate_bytes"])


def make_methods(cfg,steps=STEPS):
    return {k:(PreparedLearningCircuit(cfg,dynamics_mode="compiled_precise",
                 projection_mode="compiled_group",learning_mode="compiled_validated")
               if k.startswith("compiled") else NativeCudaChunkLearningCircuit(cfg,skip_inactive_projection=True))
            for k in methods_for_steps(steps)}


def counters(methods):
    return {k:{"dynamics":c.dynamics_backend_compile_calls,"projection":c.projection_backend_compile_calls,
               "learning":c.learning_backend_compile_calls} for k,c in methods.items()}


@torch.no_grad()
def run(output,steps=STEPS,neurons=NEURONS):
    selected=conditions(steps,neurons)
    chunks=methods_for_steps(steps)
    compiled,small,large=tuple(chunks)
    device=torch.device("cuda")
    if not torch.cuda.is_available():raise RuntimeError("actual CUDA required")
    report={"benchmark_kind":{EXTENDED_STEPS:"native_cuda_learning_large_512_v1",LONGER_STEPS:"native_cuda_learning_large_1024_v1"}[steps] if neurons==LARGE_NEURONS else {STEPS:"native_cuda_learning_long_chunk_v1",EXTENDED_STEPS:"native_cuda_learning_long_chunk_extended_v1",LONGER_STEPS:"native_cuda_learning_long_chunk_1024_v1"}[steps],"environment":_metadata(device),
        "status":"in_progress","condition":selected,"parity":{},
        "limitations":["Full competitive FP32 learning; batch one; all analog traces returned and checked.",
           f"Matched {steps}-step drive and reward waveform; {small} vs {large} isolates chunk length.",
           "Both native methods use the identical existing active FP32 kernel and validation; no default change.",
           "Warm throughput excludes independent reference validation and serialization; includes existing runtime validity.",
           "Not semantic cognition or biological fidelity."]}
    report["environment"]["cuda_device_name"]=torch.cuda.get_device_name(0)
    def publish():write_report(output,report)
    report["preflight"]=preflight(device,steps,neurons);publish()
    if not report["preflight"]["allowed"]:
        report["status"]="blocked_memory";publish()
        raise RuntimeError("long learning chunk memory preflight blocked")
    cfg,drive,reward,budget=learning_workload(neurons,steps,device)
    cfg,signal=condition(cfg,reward,budget,"competitive")
    assert cfg.connectivity.edge_count==neurons*16 and cfg.max_delay==4
    report["nonzero_reward_steps"]=int((signal!=0).sum())
    report["negative_reward_steps"]=int((signal<0).sum())
    assert (report["nonzero_reward_steps"],report["negative_reward_steps"])==(steps//8,steps//16)
    methods=make_methods(cfg,steps)
    modules={k:c._native_chunk.__name__ for k,c in methods.items() if k.startswith("active")}
    assert len(set(modules.values()))==1 and "_active" in modules[small] and "_i32" not in modules[small]
    report["native_modules"]=modules
    report["threshold"]=threshold(cfg,{"compiled":methods[compiled],small:methods[small],large:methods[large]},device)
    publish()
    for k,c in methods.items():
        report["current"]={"validation":k};publish()
        print("BEGIN validation",k,flush=True)
        report["parity"][k]=_check(cfg,drive,signal,chunks[k],_ref(cfg),c.simulate)
        print("PASSED validation",k,flush=True);publish()
    assert len({v["spikes"] for v in report["parity"].values()})==1
    assert len({v["changed_batch_edges"] for v in report["parity"].values()})==1
    report["current"]={"timing":"warmup"};publish()
    before={k:(c.native_steps,c.native_chunk_calls) for k,c in methods.items() if k.startswith("active")}
    for k,c in methods.items():_stream(c.simulate,drive,signal,chunks[k])
    _sync(device)
    cb=counters(methods)
    assert cb[compiled]["dynamics"]>0 and cb[compiled]["projection"]>0
    assert len(cb[compiled]["learning"])==2 and all(v>0 for v in cb[compiled]["learning"].values())
    assert all(cb[k]=={"dynamics":0,"projection":0,"learning":{}} for k in before)
    timings={k:[] for k in methods}
    orders=[]
    names=tuple(methods)
    for rep in range(REPEATS):
        order=tuple(names[(rep+j)%len(names)] for j in range(len(names)))
        if rep%2:order=tuple(reversed(order))
        orders.append(order)
        for k in order:
            _sync(device);start=time.perf_counter()
            state=_stream(methods[k].simulate,drive,signal,chunks[k])
            _sync(device);elapsed=time.perf_counter()-start;del state
            if not 0<elapsed<float("inf"):raise AssertionError("invalid elapsed")
            timings[k].append(elapsed)
    after=counters(methods);assert cb==after,"warm compilation invalidates timing"
    calls={}
    for k,(s0,c0) in before.items():
        c=methods[k]
        count={"steps":c.native_steps-s0,"chunks":c.native_chunk_calls-c0}
        assert count==expected_counts(steps)[k] and c.last_native_host_calls==1
        calls[k]=dict(count,host_calls_per_chunk=1,last_kernel_launches=c.last_native_dispatches)
    timing={k:{"samples_seconds":v,"median_seconds":statistics.median(v),
        "steps_s":steps/statistics.median(v),"neuron_steps_s":neurons*steps/statistics.median(v)}
        for k,v in timings.items()}
    paired={}
    for base,alt in ((small,large),(compiled,large)):
        ratios=[a/b for a,b in zip(timings[base],timings[alt],strict=True)]
        paired[alt+"_vs_"+base]={"ratios":ratios,"median_ratio":statistics.median(ratios),
            "faster_pairs":sum(x>1 for x in ratios),"median_throughput_ratio":timing[alt]["steps_s"]/timing[base]["steps_s"]}
    report.update(compile_before=cb,compile_after=after,native_calls=calls,sample_orders=orders,timing=timing,paired=paired,
                  status="complete")
    report.pop("current",None);publish()


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--steps",type=int,choices=(STEPS,EXTENDED_STEPS,LONGER_STEPS),default=STEPS)
    p.add_argument("--neurons",type=int,choices=(NEURONS,LARGE_NEURONS),default=NEURONS)
    args=p.parse_args();torch.set_num_threads(2)
    args.output.parent.mkdir(parents=True,exist_ok=True)
    if args.output.exists():raise FileExistsError("refuse to overwrite evidence")
    run(args.output,args.steps,args.neurons)


if __name__=="__main__":
    main()
