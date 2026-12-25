"""Same-run actual MPS full competitive learning; no fallback or default change."""
import argparse
import math
import statistics
import time
from pathlib import Path
import torch
from core.prepared_heterogeneous_circuit import PreparedLearningCircuit
from evaluation.heterogeneous_learning_benchmark import learning_workload,condition
from evaluation.heterogeneous_learning_scaling import _check,_ref,_stream
from evaluation.heterogeneous_circuit_benchmark import _sync,psutil
from evaluation.matched_neural_step_benchmark import _metadata
from evaluation.native_cuda_learning_scale_benchmark import threshold
from evaluation.native_cuda_scaled_shard import write_report
from evaluation.native_metal_learning_chunk import NativeMetalLearningCircuit

NEURONS=65536
STEPS=64
CHUNK=32
REPEATS=3

def preflight():
    if psutil is None:raise RuntimeError("host memory preflight unavailable")
    # Conservative shared-memory estimate covers trace, repeated reference,
    # graph layouts and private learner working state, not a claim of peak usage.
    estimate=2*1024**3
    available=int(psutil.virtual_memory().available)
    recommended=int(torch.mps.recommended_max_memory())
    used=int(torch.mps.driver_allocated_memory())
    return {"host_available_bytes":available,"mps_recommended_bytes":recommended,
        "mps_driver_allocated_bytes":used,"estimate_bytes":estimate,
        "allowed":available>=estimate and recommended-used>=estimate}

@torch.no_grad()
def run(output):
    device=torch.device("mps")
    if not torch.backends.mps.is_available():raise RuntimeError("actual Metal required")
    if not hasattr(torch.mps,"compile_shader"):raise RuntimeError("Metal shader API unavailable")
    report={"benchmark_kind":"native_metal_learning_full_v1","environment":_metadata(device),
        "status":"in_progress","condition":{"neurons":NEURONS,"edges":NEURONS*16,"steps":STEPS,
        "chunk":CHUNK,"learning":"competitive","activity":"stress"},
        "limitations":["Synthetic full competitive learning, not language or biological fidelity.",
            "FP32 batch one and full analog traces; warm timings include runtime validation.",
            "Native direct Metal dispatches; not single native host call, no default promotion."],
        "parity":{}}
    def publish():write_report(output,report)
    report["preflight"]=preflight();publish()
    if not report["preflight"]["allowed"]:
        report["status"]="blocked_memory";publish();raise RuntimeError("Metal learning memory preflight blocked")
    cfg,drive,reward,budget=learning_workload(NEURONS,STEPS,device)
    cfg,signal=condition(cfg,reward,budget,"competitive")
    assert cfg.connectivity.edge_count==NEURONS*16 and cfg.max_delay==4
    report["nonzero_reward_steps"]=int((signal!=0).sum())
    report["negative_reward_steps"]=int((signal<0).sum())
    assert (report["nonzero_reward_steps"],report["negative_reward_steps"])==(8,4)
    methods={}
    construction={}
    for key,fn in (("dense",lambda:PreparedLearningCircuit(cfg)),
                   ("compact",lambda:PreparedLearningCircuit(cfg,projection_mode="fused_active_csr_i32")),
                   ("native",lambda:NativeMetalLearningCircuit(cfg))):
        _sync(device);start=time.perf_counter();methods[key]=fn()
        _sync(device);construction[key]=time.perf_counter()-start
    report["construction_seconds"]=construction
    report["threshold"]=threshold(cfg,{"native":methods["native"]},device);publish()
    for key,method in methods.items():
        print("BEGIN",key,flush=True)
        report["parity"][key]=_check(cfg,drive,signal,CHUNK,_ref(cfg),method.simulate)
        publish()
        print("PASSED",key,flush=True)
    assert len({v["spikes"] for v in report["parity"].values()})==1
    assert len({v["changed_batch_edges"] for v in report["parity"].values()})==1
    native=methods["native"]
    before=(native.native_steps,native.native_chunk_calls)
    for method in methods.values():_stream(method.simulate,drive,signal,CHUNK)
    _sync(device)
    timings={k:[] for k in methods};names=tuple(methods)
    orders=[]
    for rep in range(REPEATS):
        order=names[rep:]+names[:rep];orders.append(order)
        for key in order:
            _sync(device);start=time.perf_counter()
            state=_stream(methods[key].simulate,drive,signal,CHUNK)
            _sync(device);elapsed=time.perf_counter()-start;del state
            assert math.isfinite(elapsed) and elapsed>0
            timings[key].append(elapsed)
    assert (native.native_steps-before[0],native.native_chunk_calls-before[1])==((REPEATS+1)*STEPS,(REPEATS+1)*STEPS//CHUNK)
    assert native.last_native_dispatches==3*CHUNK+1+int((signal[-CHUNK:]!=0).sum())
    report["native_calls"]={"steps":native.native_steps-before[0],"chunks":native.native_chunk_calls-before[1],
        "last_kernel_dispatches":native.last_native_dispatches}
    report["timing"]={k:{"samples_seconds":v,"median_seconds":statistics.median(v),"steps_s":STEPS/statistics.median(v),
        "neuron_steps_s":NEURONS*STEPS/statistics.median(v)} for k,v in timings.items()}
    report["paired"]={}
    for key in ("dense","compact"):
        ratios=[a/b for a,b in zip(timings[key],timings["native"],strict=True)]
        report["paired"]["native_vs_"+key]={"ratios":ratios,"median_ratio":statistics.median(ratios),
            "faster_pairs":sum(x>1 for x in ratios)}
    report["sample_orders"]=orders;report["status"]="complete";publish()

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",required=True,type=Path)
    args=parser.parse_args();torch.set_num_threads(2)
    args.output.parent.mkdir(parents=True,exist_ok=True)
    if args.output.exists():raise FileExistsError("refuse to overwrite evidence")
    run(args.output)

if __name__=="__main__":main()
