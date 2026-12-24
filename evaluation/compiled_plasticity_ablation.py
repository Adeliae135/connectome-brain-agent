"""Matched learning ablation: isolate compiler history indexing from math."""
from __future__ import annotations
import argparse
from contextlib import nullcontext
import json
import math
from pathlib import Path
import time
import torch
from core.compiled_dynamics import CompiledDynamics
from evaluation.compiled_plasticity_probe import (
    SIZES, MODES, STEPS, pack, unpack, finish, make_kernel, inputs, trajectory, measure,
)
from evaluation.heterogeneous_learning_benchmark import learning_workload, condition
from evaluation.heterogeneous_circuit_benchmark import _sync
from evaluation.matched_neural_step_benchmark import _metadata

VARIANTS=("compiled_whole","eager_flat","compiled_math_advanced","compiled_math_flat")


def flat_sequence(learner,sequence):
    """One static flattened gather index per distinct ring slot."""
    g=learner.graph
    cache={}
    result=[]
    for t,(spikes,slots,write,reward) in enumerate(sequence):
        slot=t%learner.max_delay
        if slot not in cache:
            cache[slot]=slots*g.n_pre+g.pre_indices
        result.append((spikes,cache[slot],write,reward))
    return tuple(result)


def make_math(learner,mode,dt):
    g,p=learner.graph,learner.config
    da=math.exp(-dt/p.tau_plus_ms)
    dp=math.exp(-dt/p.tau_minus_ms)
    # Bind modulator explicitly as a tensor input, never a captured reward.
    def numeric(emitted,arrival_trace,post_trace,weights,history,eligibility,event,modulator):
        state=pack((arrival_trace,post_trace,weights,history,eligibility),mode)
        post=emitted.to(g.dtype)
        a=arrival_trace*da
        p_trace=post_trace*dp
        delta=(p.a_plus*a*post.index_select(1,g.post_indices)
               -p.a_minus*p_trace.index_select(1,g.post_indices)*event)
        return finish(learner,mode,state,a+event,p_trace+post,delta,history,dt,modulator)
    return numeric


def split_call(learner,math_call,*,flat):
    g=learner.graph
    def step(emitted,arrival_trace,post_trace,weights,history,eligibility,edge_slots,write_slot,modulator):
        old=history.permute(1,0,2)
        if flat:
            # Reshape may copy for batch>1; included in full-call timing.
            event=old.reshape(emitted.shape[0],-1).index_select(1,edge_slots).to(g.dtype)
        else:
            event=old[:,edge_slots,g.pre_indices].to(g.dtype)
        new_history=history.index_copy(0,write_slot,emitted.unsqueeze(0))
        return math_call(emitted,arrival_trace,post_trace,weights,new_history,eligibility,event,modulator)
    return step


def candidate_for(learner,mode,dt,variant):
    if variant=="compiled_whole":
        compiled=CompiledDynamics(make_kernel(learner,mode,dt),emulate_precision_casts=True)
        return compiled,compiled
    numeric=make_math(learner,mode,dt)
    if variant=="eager_flat":
        return split_call(learner,numeric,flat=True),None
    if variant not in ("compiled_math_advanced","compiled_math_flat"):
        raise ValueError("unknown ablation variant")
    compiled=CompiledDynamics(numeric,emulate_precision_casts=True)
    return split_call(learner,compiled,flat=variant.endswith("_flat")),compiled


@torch.no_grad()
def run(device,*,sizes=SIZES,runs=3):
    if not sizes or len(sizes)>2 or len(set(sizes))!=len(sizes) or any(n<1 or n>65536 for n in sizes) or not 1<=runs<=5:
        raise ValueError("invalid bounded ablation")
    if device.type=="cuda" and not torch.cuda.is_available() or device.type=="mps" and not torch.backends.mps.is_available():
        raise RuntimeError("requested accelerator unavailable; no fallback")
    import torch._dynamo as dynamo
    report={"benchmark_kind":"compiled_plasticity_ablation_v1","environment":_metadata(device),"rows":[],
            "limitations":["Complete isolated learning step timings including arrival gather and fresh history write; no dynamics or checkpoint cost.",
            "Flat indices precomputed once per ring slot, not arrival values; index storage reported.",
            "Actual compiler backend and parity required; no speed on failed validation or timed recompile. No production change."]}
    if device.type=="cuda":
        report["environment"]["cuda_device_name"]=torch.cuda.get_device_name(device)
    for n in sizes:
        base,_,reward,budget=learning_workload(n,STEPS,device)
        for mode in MODES:
            cfg,_=condition(base,reward,budget,mode.split("_")[0])
            learner=cfg.learner()
            initial=unpack(learner.initial_state(1))
            eager=make_kernel(learner,mode,cfg.dt_ms)
            for variant in VARIANTS:
                dynamo.reset()
                call,compiler=candidate_for(learner,mode,cfg.dt_ms,variant)
                cold=None
                for period in (256,8):
                    seq=tuple(inputs(learner,mode,period))
                    flat=variant.endswith("_flat")
                    variant_seq=flat_sequence(learner,seq) if flat else seq
                    row={"neurons":n,"edges":learner.graph.edge_count,"mode":mode,"period":period,
                         "variant":variant,"steps":STEPS,"batch":1,
                         "flat_index_bytes":min(STEPS,learner.max_delay)*learner.graph.edge_count*8 if flat else 0,
                         "precision_casts":compiler is not None}
                    if not trajectory(learner,mode,cfg.dt_ms,eager,initial,seq)["passed"]:
                        raise AssertionError("eager full step disagrees with original learner")
                    row["eager"]=measure(eager,initial,seq,device,runs)
                    try:
                        with compiler.guard() if compiler is not None else nullcontext():
                            if cold is None:
                                spikes,slots,write,signal=variant_seq[0]
                                _sync(device); start=time.perf_counter()
                                call(spikes,*initial,slots,write,signal); _sync(device)
                                cold=time.perf_counter()-start
                            row["cold_first_call_seconds"]=cold
                            row["parity"]=trajectory(learner,mode,cfg.dt_ms,call,initial,variant_seq)
                            if not row["parity"]["passed"]:
                                row["status"]="parity_rejected"
                            else:
                                before=compiler.backend_compile_calls if compiler is not None else 0
                                t=measure(call,initial,variant_seq,device,runs)
                                if compiler is not None and before!=compiler.backend_compile_calls:
                                    row["status"]="recompiled_during_timing"
                                else:
                                    row["status"]="compiled_ok" if compiler is not None else "eager_ok"
                                    row["candidate"]=t
                                    row["speedup"]=row["eager"]["median_seconds"]/t["median_seconds"]
                    except Exception as exc:
                        row["status"]="compiler_error" if compiler is not None else "eager_error"
                        row["diagnostic"]=f"{type(exc).__name__}: {str(exc)[:1600]}"
                    row["backend_compile_calls"]=compiler.backend_compile_calls if compiler is not None else 0
                    if compiler is None and row["status"]!="eager_ok":
                        raise AssertionError("eager flattened indexing does not preserve learning")
                    report["rows"].append(row)
    return report


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--device",required=True,choices=("cpu","mps","cuda"))
    p.add_argument("--sizes",nargs="+",type=int,default=SIZES)
    p.add_argument("--runs",type=int,default=3)
    p.add_argument("--output",type=Path,required=True)
    a=p.parse_args()
    torch.set_num_threads(2)
    d=run(torch.device(a.device),sizes=a.sizes,runs=a.runs)
    a.output.parent.mkdir(parents=True,exist_ok=True)
    a.output.write_text(json.dumps(d,indent=2,allow_nan=False)+"\n")
    print(json.dumps(d,allow_nan=False))


if __name__=="__main__":
    main()
