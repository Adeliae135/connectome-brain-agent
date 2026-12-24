"""Isolated arrival-timed learning kernel; no neuron dynamics or ring writes."""
from __future__ import annotations
import argparse
import json
import math
from pathlib import Path
import statistics
import time
import torch
from core.compiled_dynamics import CompiledDynamics
from core.delayed_pair_stdp import DelayedPairSTDPState
from core.delayed_three_factor_stdp import DelayedThreeFactorSTDPState
from evaluation.heterogeneous_learning_benchmark import learning_workload, condition
from evaluation.heterogeneous_circuit_benchmark import _sync
from evaluation.matched_neural_step_benchmark import _metadata

SIZES=(4096,65536)
MODES=("pair","reward_zero","reward_active","competitive_zero","competitive_active")
STEPS=16


def unpack(state):
    return (state.arrival_trace,state.post_trace,state.weights_nS,state.spike_history,
            state.eligibility if isinstance(state,DelayedThreeFactorSTDPState) else state.weights_nS.new_empty((0,)))


def pack(values,mode):
    a,p,w,h,e=values
    return DelayedPairSTDPState(a,p,w,h) if mode=="pair" else DelayedThreeFactorSTDPState(a,p,w,h,e)


def finish(learner,mode,state,arrival,post,delta,history,dt,modulator):
    # Same existing update methods; retain the pre-clipping finite flags.
    f=delta.new_ones((),dtype=torch.bool)
    finite_change=finite_budget=f
    if mode=="pair":
        updated=learner._pair_update(state,arrival,post,delta,history)
    elif mode.endswith("_zero"):
        updated=learner._zero_reward_update(state,arrival,post,delta,history,dt_ms=dt)
    else:
        updated,finite_change,b=learner._reward_update(state,arrival,post,delta,history,dt_ms=dt,modulator=modulator)
        if b is not None:
            finite_budget=b
    return (*unpack(updated),delta,torch.isfinite(delta).all(),finite_change,finite_budget)


def make_kernel(learner,mode,dt):
    """Tensor-only candidate. Slot tensors are explicit fixed-shape inputs."""
    g,p=learner.graph,learner.config
    decay_a=math.exp(-dt/p.tau_plus_ms)
    decay_p=math.exp(-dt/p.tau_minus_ms)
    def step(emitted,arrival_trace,post_trace,weights,history,eligibility,edge_slots,write_slot,modulator):
        state=pack((arrival_trace,post_trace,weights,history,eligibility),mode)
        # Same stable edge order and old history as the independent eager
        # learner. Read before constructing fresh history; do not mutate.
        event=history.permute(1,0,2)[:,edge_slots,g.pre_indices].to(g.dtype)
        post=emitted.to(g.dtype)
        a=arrival_trace*decay_a
        p_trace=post_trace*decay_p
        delta=(p.a_plus*a*post.index_select(1,g.post_indices)
               -p.a_minus*p_trace.index_select(1,g.post_indices)*event)
        new_history=history.index_copy(0,write_slot,emitted.unsqueeze(0))
        return finish(learner,mode,state,a+event,p_trace+post,delta,new_history,dt,modulator)
    return step


def reference(learner,mode,dt,emitted,values,step,modulator):
    state=pack(values,mode)
    a,p,delta,h=learner._local_step_unchecked(emitted,state,logical_step=step,dt_ms=dt)
    return finish(learner,mode,state,a,p,delta,h,dt,modulator)


def inputs(learner,mode,period,batch=1):
    g=learner.graph
    neuron=torch.arange(g.n_pre,device=g.device)
    delay=torch.tensor(learner.delays,dtype=torch.int64,device=g.device)
    slots=[(i-delay).remainder(learner.max_delay) for i in range(learner.max_delay)]
    writes=[torch.tensor([i],dtype=torch.int64,device=g.device) for i in range(learner.max_delay)]
    for t in range(STEPS):
        emitted=torch.stack([(neuron+t+3*b)%period==0 for b in range(batch)])
        reward=g.weights_nS.new_zeros(batch)
        if mode.endswith("_active"):
            reward=g.weights_nS.new_tensor([(-1.)**(t+b) for b in range(batch)])
        yield emitted,slots[t%learner.max_delay],writes[t%learner.max_delay],reward


def comparison(expected,actual):
    if len(expected)!=len(actual):
        raise AssertionError("learning output count changed")
    maximum=0.
    ok=True
    for ref,got in zip(expected,actual,strict=True):
        if ref.shape!=got.shape or ref.dtype!=got.dtype or ref.device!=got.device:
            raise AssertionError("learning output metadata changed")
        if ref.dtype==torch.bool:
            ok=ok and torch.equal(ref,got)
        else:
            if not bool(torch.isfinite(ref).all() & torch.isfinite(got).all()):
                return {"passed":False,"max_abs_error":None,"reason":"nonfinite output"}
            if ref.numel():
                error=float((ref-got).abs().max())
                if not math.isfinite(error):
                    return {"passed":False,"max_abs_error":None,"reason":"nonfinite difference"}
                maximum=max(maximum,error)
            ok=ok and bool(torch.allclose(ref,got,rtol=1e-4,atol=2e-3))
    # Invalid intermediate flags never count as successful parity, even
    # if both paths agree on the failure.
    ok=ok and all(bool(v) for v in actual[-3:]) and all(bool(v) for v in expected[-3:])
    return {"passed":ok,"max_abs_error":maximum}


def trajectory(learner,mode,dt,call,initial,sequence):
    ref=got=initial
    largest=0.
    for t,(spikes,slots,write,reward) in enumerate(sequence):
        expected=reference(learner,mode,dt,spikes,ref,t,reward)
        actual=call(spikes,*got,slots,write,reward)
        check=comparison(expected,actual)
        if not check["passed"]:
            return check
        largest=max(largest,check["max_abs_error"])
        ref,got=expected[:5],actual[:5]
        learner.validate(pack(ref,mode),spikes.shape[0],t+1)
        try:
            learner.validate(pack(got,mode),spikes.shape[0],t+1)
        except ValueError as exc:
            return {"passed":False,"max_abs_error":largest,"reason":str(exc)}
    return {"passed":True,"max_abs_error":largest,
            "changed_batch_edges":int((got[2]!=initial[2]).sum())}


def measure(call,initial,sequence,device,runs):
    samples=[]
    for _ in range(runs):
        values=initial
        _sync(device); start=time.perf_counter()
        for spikes,slots,write,reward in sequence:
            values=call(spikes,*values,slots,write,reward)[:5]
        _sync(device); samples.append(time.perf_counter()-start)
    median=statistics.median(samples)
    return {"samples_seconds":samples,"median_seconds":median,"steps_per_second":len(sequence)/median}


@torch.no_grad()
def run(device,*,sizes=SIZES,runs=3):
    if not sizes or len(sizes)>2 or len(set(sizes))!=len(sizes) or any(n<1 or n>65536 for n in sizes) or not 1<=runs<=5:
        raise ValueError("invalid bounded plasticity probe")
    if device.type=="cuda" and not torch.cuda.is_available() or device.type=="mps" and not torch.backends.mps.is_available():
        raise RuntimeError("requested accelerator unavailable; no fallback")
    import torch._dynamo as dynamo
    report={"benchmark_kind":"compiled_plasticity_probe_v1","environment":_metadata(device),"rows":[],
            "limitations":["Only learning state update, history, delta and pre-clipping finite flags timed.",
            "No neuron integration, synaptic transmission, full prepared validation or checkpoint cost.",
            "Fixed-shape input slots; reward-zero and signed-active cases are separate; no production path change.",
            "Every step compared against original learner and validated before timing; no speed on rejected cases."]}
    if device.type=="cuda":
        report["environment"]["cuda_device_name"]=torch.cuda.get_device_name(device)
    for n in sizes:
        base,_,reward,budget=learning_workload(n,STEPS,device)
        for mode in MODES:
            cfg,_=condition(base,reward,budget,mode.split("_")[0])
            learner=cfg.learner()
            initial=unpack(learner.initial_state(1))
            eager=make_kernel(learner,mode,cfg.dt_ms)
            dynamo.reset()
            candidate=CompiledDynamics(eager,emulate_precision_casts=True)
            cold=None
            for period in (256,8):
                sequence=tuple(inputs(learner,mode,period))
                row={"neurons":n,"edges":cfg.connectivity.edge_count,"mode":mode,"period":period,
                     "steps":STEPS,"batch":1,"precision_casts":True}
                if not trajectory(learner,mode,cfg.dt_ms,eager,initial,sequence)["passed"]:
                    raise AssertionError("eager kernel disagrees with original learner")
                row["eager"]=measure(eager,initial,sequence,device,runs)
                try:
                    with candidate.guard():
                        if cold is None:
                            spikes,slots,write,signal=sequence[0]
                            _sync(device); start=time.perf_counter()
                            candidate(spikes,*initial,slots,write,signal); _sync(device)
                            cold=time.perf_counter()-start
                        row["cold_first_call_seconds"]=cold
                        row["parity"]=trajectory(learner,mode,cfg.dt_ms,candidate,initial,sequence)
                        if not row["parity"]["passed"]:
                            row["status"]="parity_rejected"
                        else:
                            before=candidate.backend_compile_calls
                            t=measure(candidate,initial,sequence,device,runs)
                            if before!=candidate.backend_compile_calls:
                                row["status"]="recompiled_during_timing"
                            else:
                                row["status"]="compiled_ok"
                                row["compiled"]=t
                                row["speedup"]=row["eager"]["median_seconds"]/t["median_seconds"]
                except Exception as exc:
                    row["status"]="compiler_error"
                    row["diagnostic"]=f"{type(exc).__name__}: {str(exc)[:1600]}"
                row["backend_compile_calls"]=candidate.backend_compile_calls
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
