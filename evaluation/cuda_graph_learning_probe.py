"""Experimental CUDA graph replay of a fixed-shape pure learning chunk.

No prepared runtime, recurrent dynamics, ring scheduling or checkpoint changes.
All intermediate outputs are retained and checked against the original learner.
"""
from __future__ import annotations
import argparse
import json
import math
from pathlib import Path
import statistics
import time
import torch
from core.compiled_plasticity import make_kernel, pack, unpack
from evaluation.compiled_plasticity_probe import comparison, reference
from evaluation.heterogeneous_learning_benchmark import learning_workload, condition
from evaluation.heterogeneous_circuit_benchmark import _sync
from evaluation.matched_neural_step_benchmark import _metadata

STEPS=16
SIZES=(4096,65536)
MODES=("pair","reward","competitive")


def signal_plan(mode):
    return (False,)*STEPS if mode=="pair" else tuple(t in (5,13) for t in range(STEPS))


def scenario(learner,mode,period,phase=0,batch=1):
    g=learner.graph
    neuron=torch.arange(g.n_pre,device=g.device)
    emitted=torch.stack([torch.stack([(neuron+t+phase+3*b)%period==0 for b in range(batch)]) for t in range(STEPS)])
    reward=g.weights_nS.new_zeros((STEPS,batch))
    if mode!="pair":
        reward[5]=g.weights_nS.new_tensor([(-1.)**(phase+b) for b in range(batch)])
        reward[13]=-reward[5]
    return emitted,reward


def validate_operands(initial,emitted,reward,template,plan):
    expected,expected_emitted,expected_reward=template
    for a,b in zip((*initial,emitted,reward),(*expected,expected_emitted,expected_reward),strict=True):
        if a.shape!=b.shape or a.dtype!=b.dtype or a.device!=b.device:
            raise ValueError("graph operand shape/device/dtype changed")
    if tuple((reward!=0).any(dim=1).cpu().tolist())!=plan or not bool(torch.isfinite(reward).all()):
        raise ValueError("reward differs from captured zero/nonzero schedule or is nonfinite")


def make_chunk(learner,mode,dt,start=0,*,summarize=None,retain_intermediates=True):
    """Prepare slot tensors once for this logical start modulo the history ring."""
    if summarize is None and not retain_intermediates:
        raise ValueError("compact output requires per-step validation summaries")
    g=learner.graph
    delays=torch.tensor(learner.delays,dtype=torch.int64,device=g.device)
    # Bounded by 16 steps; only one per actual slot. No cached arrivals.
    cache={}
    plan=signal_plan(mode)
    branches=tuple("pair" if mode=="pair" else mode+("_active" if active else "_zero") for active in plan)
    kernels={branch:make_kernel(learner,branch,dt) for branch in set(branches)}
    for t in range(STEPS):
        slot=(start+t)%learner.max_delay
        if slot not in cache:
            write=torch.tensor([slot],dtype=torch.int64,device=g.device)
            cache[slot]=((write-delays).remainder(learner.max_delay),write)
    def chunk(initial,emitted,reward):
        values=initial
        outputs=[]
        checks=[]
        for t,branch in enumerate(branches):
            slots,write=cache[(start+t)%learner.max_delay]
            row=kernels[branch](emitted[t],*values,slots,write,reward[t])
            if retain_intermediates:
                outputs.append(row)
            if summarize is not None:
                checks.append(summarize(row))
            values=row[:5]
        if summarize is None:
            return tuple(outputs)
        # The compact capture does not retain earlier state/delta tensors.
        # Both variants retain the same ordered per-step validity flags.
        summary=(torch.stack(checks),)
        return (*outputs,summary) if retain_intermediates else (values,summary)
    return chunk


class GraphChunk:
    """Capture one fixed input shape/schedule; copy live inputs each replay.

    Returned snapshots cannot alias graph-owned mutable buffers. This is
    synchronous with the current CUDA stream's ordering; caller synchronizes
    before host inspection. No fallback to eager on capture/replay failure.
    """
    def __init__(self,chunk,initial,emitted,reward,plan,*,on_warmed=None):
        if emitted.device.type!="cuda" or not torch.cuda.is_available():
            raise RuntimeError("CUDA graph capture requires actual CUDA; no fallback")
        self.device=emitted.device
        self.plan=plan
        self.static=tuple(x.detach().clone().contiguous() for x in initial)
        self.emitted=emitted.detach().clone().contiguous()
        self.reward=reward.detach().clone().contiguous()
        validate_operands(initial,emitted,reward,(self.static,self.emitted,self.reward),plan)
        with torch.cuda.device(self.device):
            stream=torch.cuda.Stream(device=self.device)
            current=torch.cuda.current_stream(self.device)
            stream.wait_stream(current)
            with torch.cuda.stream(stream):
                for _ in range(2):
                    warm=chunk(self.static,self.emitted,self.reward)
                    del warm
            current.wait_stream(stream)
            # Explicit side-stream warmup and synchronization before capture.
            torch.cuda.synchronize(self.device)
            if on_warmed is not None:
                on_warmed()
            self.graph=torch.cuda.CUDAGraph()
            with torch.cuda.graph(self.graph,stream=stream):
                self.outputs=chunk(self.static,self.emitted,self.reward)
            self.replays=0

    def __call__(self,initial,emitted,reward):
        validate_operands(initial,emitted,reward,(self.static,self.emitted,self.reward),self.plan)
        with torch.cuda.device(self.device):
            for target,value in zip(self.static,initial,strict=True):
                target.copy_(value)
            self.emitted.copy_(emitted)
            self.reward.copy_(reward)
            self.graph.replay()
            self.replays+=1
            # Full intermediate materialization, including zero-reward
            # shared weights and boolean validity flags, within warm timing.
            return tuple(tuple(x.clone() for x in row) for row in self.outputs)


def check_chunk(learner,mode,dt,initial,emitted,reward,actual,start=0):
    if len(actual)!=STEPS:
        raise AssertionError("wrong chunk output count")
    ref=initial
    max_error=0.
    for t,active in enumerate(signal_plan(mode)):
        branch="pair" if mode=="pair" else mode+("_active" if active else "_zero")
        expected=reference(learner,branch,dt,emitted[t],ref,start+t,reward[t])
        result=comparison(expected,actual[t])
        if not result["passed"]:
            return result
        ref=expected[:5]
        max_error=max(max_error,result["max_abs_error"])
        learner.validate(pack(ref,branch),emitted.shape[1],start+t+1)
        try:
            learner.validate(pack(actual[t][:5],branch),emitted.shape[1],start+t+1)
        except ValueError as e:
            return {"passed":False,"max_abs_error":max_error,"reason":str(e)}
    return {"passed":True,"max_abs_error":max_error,
            "changed_batch_edges":int((actual[-1][2]!=initial[2]).sum())}


def measure(call,cases,device,runs):
    samples=[]
    for _ in range(runs):
        _sync(device); start=time.perf_counter()
        for operands in cases:
            result=call(*operands)
            del result
        _sync(device); samples.append(time.perf_counter()-start)
    median=statistics.median(samples)
    return {"samples_seconds":samples,"median_seconds":median,"steps_per_second":len(cases)*STEPS/median}


@torch.no_grad()
def run(device,*,sizes=SIZES,runs=3):
    if not sizes or len(sizes)>2 or len(set(sizes))!=len(sizes) or any(n<1 or n>65536 for n in sizes) or not 1<=runs<=5:
        raise ValueError("invalid bounded graph experiment")
    if device.type!="cuda" or not torch.cuda.is_available():
        raise RuntimeError("actual CUDA required for graph replay; no fallback")
    report={"benchmark_kind":"cuda_graph_learning_probe_v1","environment":_metadata(device),"rows":[],
            "limitations":["Pure learning chunk only, not full recurrent circuit. All intermediate state snapshots retained.",
            "Fixed 16-step reward schedule, logical ring start modulo, shape and device; different live spikes, reward signs and initial state copied each replay.",
            "Warm timing includes input schedule validation, copies, graph replay and independent output clones; no compile or capture time.",
            "No graph replay speed reported on capture failure or rejected parity; no fallback."]}
    report["environment"]["cuda_device_name"]=torch.cuda.get_device_name(device)
    for n in sizes:
        base,_,reward,budget=learning_workload(n,STEPS,device)
        for mode in MODES:
            cfg,_=condition(base,reward,budget,mode)
            learner=cfg.learner()
            initial=unpack(learner.initial_state(1))
            chunk=make_chunk(learner,mode,cfg.dt_ms)
            for period in (256,8):
                em1,r1=scenario(learner,mode,period,phase=0)
                em2,r2=scenario(learner,mode,period,phase=1)
                template=(initial,em1,r1)
                plan=signal_plan(mode)
                def eager(init,em,reward):
                    validate_operands(init,em,reward,template,plan)
                    return chunk(init,em,reward)
                # Validate both fresh trajectory and continuation with a
                # different state and signed reward on replay. For a ring
                # whose length is not a divisor of STEPS, this experiment
                # rejects reuse rather than replay at the wrong offset.
                if STEPS%learner.max_delay:
                    raise ValueError("fixed graph probe requires aligned continuation")
                original1=eager(initial,em1,r1)
                prior=original1[-1][:5]
                # Original output tensors are immutable; independent copies
                # ensure captured inputs cannot alias the earlier result.
                prior=tuple(x.clone() for x in prior)
                original2=eager(prior,em2,r2)
                if not check_chunk(learner,mode,cfg.dt_ms,initial,em1,r1,original1)["passed"] or not check_chunk(
                    learner,mode,cfg.dt_ms,prior,em2,r2,original2,start=STEPS)["passed"]:
                    raise AssertionError("eager chunk does not match original learner")
                del original1,original2
                cases=((initial,em1,r1),(prior,em2,r2))
                row={"neurons":n,"edges":learner.graph.edge_count,"mode":mode,"period":period,
                     "steps":STEPS,"batch":1,"eager":measure(eager,cases,device,runs)}
                try:
                    torch.cuda.reset_peak_memory_stats(device)
                    _sync(device); start=time.perf_counter()
                    graph=GraphChunk(chunk,initial,em1,r1,plan)
                    _sync(device); row["capture_seconds"]=time.perf_counter()-start
                    got1=graph(*cases[0])
                    got2=graph(*cases[1])
                    # Check first snapshot again after second replay, catching
                    # stale input, aliasing, and graph output reuse failures.
                    c1=check_chunk(learner,mode,cfg.dt_ms,initial,em1,r1,got1)
                    c2=check_chunk(learner,mode,cfg.dt_ms,prior,em2,r2,got2,start=STEPS)
                    row["parity"]={"first":c1,"continuation":c2,"passed":c1["passed"] and c2["passed"]}
                    del got1,got2
                    if not row["parity"]["passed"]:
                        row["status"]="parity_rejected"
                    else:
                        before=graph.replays
                        t=measure(graph,cases,device,runs)
                        if graph.replays-before!=len(cases)*runs:
                            raise AssertionError("graph replay count mismatch")
                        row["status"]="graph_ok"
                        row["graph"]=t
                        row["speedup"]=row["eager"]["median_seconds"]/t["median_seconds"]
                    row["graph_replays"]=graph.replays
                    row["cuda_peak_allocated_bytes"]=torch.cuda.max_memory_allocated(device)
                    del graph
                except Exception as exc:
                    row["status"]="graph_error"
                    row["diagnostic"]=f"{type(exc).__name__}: {str(exc)[:1600]}"
                    row.pop("graph",None); row.pop("speedup",None)
                report["rows"].append(row)
    return report


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--sizes",nargs="+",type=int,default=SIZES)
    p.add_argument("--runs",type=int,default=3)
    p.add_argument("--output",type=Path,required=True)
    a=p.parse_args()
    torch.set_num_threads(2)
    d=run(torch.device("cuda"),sizes=a.sizes,runs=a.runs)
    a.output.parent.mkdir(parents=True,exist_ok=True)
    a.output.write_text(json.dumps(d,indent=2,allow_nan=False)+"\n")
    print(json.dumps(d,allow_nan=False))


if __name__=="__main__":
    main()
