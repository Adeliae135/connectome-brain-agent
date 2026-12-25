"""Matched long-horizon MPS full competitive learning chunk ablation."""
import argparse
import math
import statistics
import time
from pathlib import Path
import torch
from core.prepared_heterogeneous_circuit import PreparedLearningCircuit
from core.delayed_pair_stdp import MAX_PLASTICITY_ELEMENTS
from evaluation.heterogeneous_learning_benchmark import learning_workload,condition
from evaluation.heterogeneous_learning_scaling import _check,_ref,_stream
from evaluation.heterogeneous_circuit_benchmark import _sync,psutil
from evaluation.matched_neural_step_benchmark import _metadata
from evaluation.native_cuda_learning_scale_benchmark import threshold
from evaluation.native_cuda_scaled_shard import write_report
from evaluation.native_metal_learning_chunk import NativeMetalLearningCircuit

N=65536
STEPS=256
REPEATS=5
CHUNKS={"compact128":128,"native32":32,"native64":64,"native128":128}

def planning():
    e=N*16
    elements=3*e+N+4*N
    # Conservative unified-memory headroom: don't count it twice as independent pools.
    estimate=max(5*1024**3//2,N*STEPS*12+N*max(CHUNKS.values())*17*4+e*256+1024**3)
    return {"native_state_elements":elements,"native_state_limit":MAX_PLASTICITY_ELEMENTS,
        "state_allowed":elements<=MAX_PLASTICITY_ELEMENTS,"estimate_bytes":estimate}

def preflight():
    if psutil is None:raise RuntimeError("host memory preflight unavailable")
    p=planning();available=int(psutil.virtual_memory().available)
    recommended=int(torch.mps.recommended_max_memory());used=int(torch.mps.driver_allocated_memory())
    return dict(p,host_available_bytes=available,mps_recommended_bytes=recommended,mps_driver_allocated_bytes=used,
        allowed=p["state_allowed"] and min(available,recommended-used)>=p["estimate_bytes"])

def count(chunks,steps=STEPS):
    if chunks not in CHUNKS.values() or steps%chunks or chunks>=steps:raise ValueError("unbounded chunk")
    return {"steps":steps,"chunks":steps//chunks,"last_dispatches":3*chunks+1+chunks//8}

@torch.no_grad()
def run(output):
    device=torch.device("mps")
    if not torch.backends.mps.is_available():raise RuntimeError("actual MPS required")
    report={"benchmark_kind":"native_metal_learning_long_v1","environment":_metadata(device),"status":"in_progress",
        "condition":{"neurons":N,"edges":N*16,"steps":STEPS,"method_chunks":CHUNKS,"learning":"competitive","activity":"stress"},
        "limitations":["FP32 synthetic full competitive learning, full analog trace, batch one.",
            "Same native object and shader across all native chunk lengths. Compact eager control uses identical 128-step chunk.",
            "Five counterbalanced paired timings; actual boundary validation kept. No default or cognition claim."],
        "parity":{}}
    def publish():write_report(output,report)
    report["preflight"]=preflight();publish()
    if not report["preflight"]["allowed"]:
        report["status"]="blocked_memory";publish();raise RuntimeError("MPS unified-memory preflight blocked")
    cfg,drive,reward,budget=learning_workload(N,STEPS,device)
    cfg,signal=condition(cfg,reward,budget,"competitive")
    assert cfg.connectivity.edge_count==N*16 and cfg.max_delay==4
    report["nonzero_reward_steps"]=int((signal!=0).sum());report["negative_reward_steps"]=int((signal<0).sum())
    assert (report["nonzero_reward_steps"],report["negative_reward_steps"])==(32,16)
    compact=PreparedLearningCircuit(cfg,projection_mode="fused_active_csr_i32")
    native=NativeMetalLearningCircuit(cfg)
    methods={k:compact if k.startswith("compact") else native for k in CHUNKS}
    report["threshold"]=threshold(cfg,{"native":native},device);publish()
    for k,c in methods.items():
        report["current"]={"validation":k};publish()
        print("BEGIN",k,flush=True)
        report["parity"][k]=_check(cfg,drive,signal,CHUNKS[k],_ref(cfg),c.simulate)
        print("PASSED",k,flush=True);publish()
    assert len({v["spikes"] for v in report["parity"].values()})==1
    assert len({v["changed_batch_edges"] for v in report["parity"].values()})==1
    counts={k:{"steps":0,"chunks":0,"last_dispatches":0} for k in CHUNKS if k.startswith("native")}
    def stream(k):
        c=methods[k];before=(native.native_steps,native.native_chunk_calls)
        state=_stream(c.simulate,drive,signal,CHUNKS[k])
        if k in counts:
            got={"steps":native.native_steps-before[0],"chunks":native.native_chunk_calls-before[1],
                 "last_dispatches":native.last_native_dispatches}
            assert got==count(CHUNKS[k])
            counts[k]["steps"]+=got["steps"];counts[k]["chunks"]+=got["chunks"];counts[k]["last_dispatches"]=got["last_dispatches"]
        return state
    for k in CHUNKS:stream(k)
    _sync(device)
    timings={k:[] for k in CHUNKS};names=tuple(CHUNKS);orders=[]
    for rep in range(REPEATS):
        order=tuple(names[(rep+j)%len(names)] for j in range(len(names)))
        if rep%2:order=tuple(reversed(order))
        orders.append(order)
        for k in order:
            _sync(device);start=time.perf_counter();state=stream(k)
            _sync(device);elapsed=time.perf_counter()-start;del state
            assert math.isfinite(elapsed) and elapsed>0
            timings[k].append(elapsed)
    for k,got in counts.items():
        expected=count(CHUNKS[k]);assert got==dict(steps=expected["steps"]*(REPEATS+1),
            chunks=expected["chunks"]*(REPEATS+1),last_dispatches=expected["last_dispatches"])
    timing={k:{"samples_seconds":v,"median_seconds":statistics.median(v),"steps_s":STEPS/statistics.median(v),
         "neuron_steps_s":N*STEPS/statistics.median(v)} for k,v in timings.items()}
    paired={}
    for a,b in (("native32","native64"),("native64","native128"),("native32","native128"),("compact128","native128")):
        ratios=[x/y for x,y in zip(timings[a],timings[b],strict=True)]
        paired[b+"_vs_"+a]={"ratios":ratios,"median_ratio":statistics.median(ratios),"faster_pairs":sum(x>1 for x in ratios),
            "median_throughput_ratio":timing[b]["steps_s"]/timing[a]["steps_s"]}
    report.update(timing=timing,paired=paired,native_calls=counts,sample_orders=orders,status="complete")
    report.pop("current",None);publish()

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--output",required=True,type=Path)
    args=p.parse_args();torch.set_num_threads(2)
    args.output.parent.mkdir(parents=True,exist_ok=True)
    if args.output.exists():raise FileExistsError("refuse to overwrite evidence")
    run(args.output)
if __name__=="__main__":main()
