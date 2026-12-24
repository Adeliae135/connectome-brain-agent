"""Isolated fixed-shape compiled recurrent projection experiment.

Only spike-to-delay/polarity group reductions are timed. Ring writes, neuron
integration, learning, checkpoint validation and biological claims are excluded.
"""
from __future__ import annotations
import argparse
import json
import math
from pathlib import Path
import statistics
import time
import torch
from core.compiled_dynamics import CompiledDynamics
from core.prepared_heterogeneous_circuit import PreparedFixedCircuit
from evaluation.heterogeneous_learning_benchmark import learning_workload
from evaluation.heterogeneous_circuit_benchmark import _sync
from evaluation.matched_neural_step_benchmark import _metadata

SIZES=(4096,65536)
STEPS=16


def make_group_projection(groups, count):
    """Use the exact stable prepared dense group partition, return fresh sums.

    Nothing touches a pending ring. Weights are supplied each step (fixed
    [edge] or emission-time learned [batch,edge]); no cached learned values.
    """
    static=tuple((rows,pre,post) for _,_,rows,pre,post,_ in groups)

    def project(emitted,weights):
        batch=emitted.shape[0]
        out=[]
        for rows,pre,post in static:
            local=weights.index_select(weights.ndim-1,rows)
            increments=emitted.index_select(1,pre).to(weights.dtype)*local
            dest=weights.new_zeros((batch,count))
            dest.index_add_(1,post,increments)
            out.append(dest)
        return tuple(out)
    return project


def reference(groups, count, emitted, weights):
    result=[]
    for _,_,rows,pre,post,_ in groups:
        selected=weights[...,rows]
        values=emitted[:,pre].to(weights.dtype)*selected
        target=weights.new_zeros((emitted.shape[0],count))
        target.index_add_(1,post,values)
        result.append(target)
    return tuple(result)


def comparison(expected,actual):
    if len(expected)!=len(actual):
        raise AssertionError("projection group count changed")
    maximum=0.
    valid=True
    for ref,got in zip(expected,actual,strict=True):
        if ref.shape!=got.shape or ref.dtype!=got.dtype or ref.device!=got.device:
            raise AssertionError("projection output metadata changed")
        if not bool(torch.isfinite(got).all() & (got>=0).all() & torch.isfinite(ref).all() & (ref>=0).all()):
            return {"passed":False,"max_abs_error_nS":None,"reason":"nonfinite or negative reduction"}
        error=float((ref-got).abs().max())
        if not math.isfinite(error):
            return {"passed":False,"max_abs_error_nS":None,"reason":"nonfinite difference"}
        maximum=max(maximum,error)
        # Existing circuit numeric comparison tolerances, not relaxed.
        valid=valid and bool(torch.allclose(ref,got,rtol=1e-4,atol=2e-3))
    return {"passed":valid,"max_abs_error_nS":maximum}


def workload(cfg,batch,period,learned):
    g=cfg.connectivity
    neuron=torch.arange(g.n_pre,device=g.device)
    rows=[]
    for i in range(STEPS):
        emitted=torch.stack([(neuron+i+3*b)%period==0 for b in range(batch)])
        weights=g.weights_nS
        if learned:
            # Positive changing emission weights; inhibitory edges unchanged.
            scale=1.+.01*(i+1)
            weights=torch.where(g.is_inhibitory,weights,weights*scale).expand(batch,-1).contiguous()
        rows.append((emitted,weights))
    return rows


def measure(call,inputs,device,runs):
    samples=[]
    for _ in range(runs):
        _sync(device); start=time.perf_counter()
        for spikes,weights in inputs:
            call(spikes,weights)
        _sync(device); samples.append(time.perf_counter()-start)
    return {"samples_seconds":samples,"median_seconds":statistics.median(samples),
            "steps_per_second":len(inputs)/statistics.median(samples)}


@torch.no_grad()
def run(device,*,sizes=SIZES,runs=3):
    if not sizes or len(sizes)>2 or len(set(sizes))!=len(sizes) or any(n<1 or n>65536 for n in sizes) or not 1<=runs<=5:
        raise ValueError("invalid bounded projection probe")
    if device.type=="cuda" and not torch.cuda.is_available() or device.type=="mps" and not torch.backends.mps.is_available():
        raise RuntimeError("requested accelerator unavailable; no fallback")
    import torch._dynamo as dynamo
    report={"benchmark_kind":"compiled_projection_probe_v1","environment":_metadata(device),"rows":[],
            "limitations":["Group sums only, no pending ring writes, dynamics, learning or checkpoint costs.",
            "Same stable edge order and fixed inputs; reduction differences evaluated against same-device eager reference.",
            "No validated throughput on failed parity, compiler error or timed recompilation. No production path change."]}
    if device.type=="cuda":
        report["environment"]["cuda_device_name"]=torch.cuda.get_device_name(device)
    for n in sizes:
        cfg,_,_,_=learning_workload(n,STEPS,device)
        prepared=PreparedFixedCircuit(cfg)
        groups=prepared._groups
        if not groups:
            raise AssertionError("benchmark requires nonempty projection groups")
        for learned in (False,True):
            dynamo.reset()
            eager=make_group_projection(groups,n)
            candidate=CompiledDynamics(eager,emulate_precision_casts=True)
            cold=None
            for period in (256,8):
                inputs=workload(cfg,1,period,learned)
                row={"neurons":n,"edges":cfg.connectivity.edge_count,"groups":len(groups),
                     "weight_mode":"changing" if learned else "fixed","period":period,"steps":STEPS,"batch":1,
                     "spike_fraction":sum(int(x.sum()) for x,_ in inputs)/(STEPS*n),
                     "precision_casts":True,"eager":measure(eager,inputs,device,runs)}
                try:
                    with candidate.guard():
                        if cold is None:
                            _sync(device); start=time.perf_counter()
                            candidate(*inputs[0]); _sync(device)
                            cold=time.perf_counter()-start
                        row["cold_first_call_seconds"]=cold
                        parity=[]
                        for spikes,weights in inputs:
                            ref=reference(groups,n,spikes,weights)
                            parity.append(comparison(ref,candidate(spikes,weights)))
                            if not comparison(ref,eager(spikes,weights))["passed"]:
                                raise AssertionError("eager helper does not match independent reference")
                        row["parity"]={"passed":all(x["passed"] for x in parity),
                            "max_abs_error_nS":max((x["max_abs_error_nS"] for x in parity if x["max_abs_error_nS"] is not None),default=None)}
                        if not row["parity"]["passed"]:
                            row["status"]="parity_rejected"
                        else:
                            before=candidate.backend_compile_calls
                            t=measure(candidate,inputs,device,runs)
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
