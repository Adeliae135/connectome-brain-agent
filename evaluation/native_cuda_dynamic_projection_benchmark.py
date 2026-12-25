"""Actual bounded end-to-end CUDA competitive learner comparison."""
from __future__ import annotations
import argparse
import statistics
import time
from pathlib import Path
import torch

from core.prepared_heterogeneous_circuit import PreparedLearningCircuit
from evaluation.native_cuda_dynamic_projection import NativeCudaProjectionLearningCircuit
from evaluation.heterogeneous_learning_benchmark import learning_workload,condition
from evaluation.heterogeneous_learning_scaling import _check,_ref,_stream
from evaluation.heterogeneous_circuit_benchmark import _sync
from evaluation.matched_neural_step_benchmark import _metadata
from evaluation.native_cuda_scaled_shard import write_report


@torch.no_grad()
def run(output):
    device=torch.device("cuda")
    if not torch.cuda.is_available():
        raise RuntimeError("actual CUDA required")
    n,steps,chunk=65536,32,16
    report={"benchmark_kind":"native_cuda_dynamic_projection_v1","environment":_metadata(device),
            "status":"in_progress","rows":[],"selected_conditions":[{"neurons":n,"steps":steps,"chunk":chunk,
            "activity_regime":"stress","learning":"competitive"}],
            "limitations":["Complete FP32 learning circuit with exact original rules and checkpoint validation.",
                "Both candidates use compiled_precise dynamics and compiled_validated learning; projection differs.",
                "Same-run comparison, not a cross-run regression or semantic cognition measurement.",
                "No default change. Native projection preserves emission-time weights, original delayed ring additions and validation."]}
    report["environment"]["cuda_device_name"]=torch.cuda.get_device_name(0)
    free,total=torch.cuda.mem_get_info(device)
    report["construction"]={"cuda_free_bytes":int(free),"cuda_total_bytes":int(total)}
    write_report(output,report)
    # Preserve original learner element cap and conservative actual available-memory boundary.
    if free<3*1024**3:
        report["status"]="blocked_memory";write_report(output,report)
        raise RuntimeError("insufficient measured free GPU memory")
    cfg,drive,reward,budget=learning_workload(n,steps,device)
    cfg,signal=condition(cfg,reward,budget,"competitive")
    kwargs=dict(dynamics_mode="compiled_precise",learning_mode="compiled_validated")
    methods={"compiled":PreparedLearningCircuit(cfg,projection_mode="compiled_group",**kwargs),
             "native":NativeCudaProjectionLearningCircuit(cfg,**kwargs)}
    parity={}
    for k,circuit in methods.items():
        print("BEGIN validation",k,flush=True)
        parity[k]=_check(cfg,drive,signal,chunk,_ref(cfg),circuit.simulate)
        assert parity[k]["changed_batch_edges"]>0
        print("PASSED validation",k,flush=True)
    report["parity"]=parity
    write_report(output,report)
    native=methods["native"]
    before=native.native_projection_calls
    # Warm after reference parity, then counterbalance three samples.
    for c in methods.values():
        _stream(c.simulate,drive,signal,chunk)
    _sync(device)
    timings={k:[] for k in methods}
    def counters():
        return {k:{"dynamics":c.dynamics_backend_compile_calls,
                   "projection":c.projection_backend_compile_calls,
                   "learning":c.learning_backend_compile_calls} for k,c in methods.items()}
    compile_before=counters()
    assert compile_before["compiled"]["dynamics"]>0 and compile_before["compiled"]["projection"]>0
    assert len(compile_before["compiled"]["learning"])==2 and all(v>0 for v in compile_before["compiled"]["learning"].values())
    assert compile_before["native"]["projection"]==0
    assert len(compile_before["native"]["learning"])==2 and all(v>0 for v in compile_before["native"]["learning"].values())
    for i in range(3):
        for k in tuple(methods) if i%2==0 else tuple(reversed(methods)):
            _sync(device);start=time.perf_counter()
            state=_stream(methods[k].simulate,drive,signal,chunk)
            _sync(device);elapsed=time.perf_counter()-start
            if not 0<elapsed<float("inf"):raise AssertionError("invalid timer")
            timings[k].append(elapsed);del state
    compile_after=counters()
    assert compile_before==compile_after,"warm compilation invalidates timing"
    assert native.native_projection_calls-before==4*steps,"native projection not invoked for all steps"
    timing={k:{"samples_seconds":v,"median_seconds":statistics.median(v),
               "steps_s":steps/statistics.median(v),"neuron_steps_s":n*steps/statistics.median(v)}
            for k,v in timings.items()}
    report["rows"].append({"neurons":n,"edges":cfg.connectivity.edge_count,
        "steps":steps,"chunk":chunk,"activity_regime":"stress","learning":"competitive",
        "nonzero_reward_steps":int((signal!=0).sum()),"negative_reward_steps":int((signal<0).sum()),
        "compile_before":compile_before,"compile_after":compile_after,
        "native_projection_calls_measured_and_warm":native.native_projection_calls-before,
        "parity":parity,"timing":timing,"native_vs_compiled":timing["native"]["steps_s"]/timing["compiled"]["steps_s"]})
    report["status"]="complete"
    write_report(output,report)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output",type=Path,required=True)
    args=p.parse_args()
    torch.set_num_threads(2)
    args.output.parent.mkdir(parents=True,exist_ok=True)
    if args.output.exists():raise FileExistsError("refuse to overwrite evidence")
    run(args.output)


if __name__=="__main__":
    main()
