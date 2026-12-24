"""Ablate CUDA graph output retention with equal per-step numerical validation.

Diagnostic only: no prepared runtime, checkpoint or reference learner changes.
Full capture retains all intermediates; compact capture retains final state and
ordered validity flags only. Both execute the same tensor checks on every step.
"""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import time
import torch
from core.compiled_plasticity import pack, unpack
from evaluation.compiled_plasticity_probe import comparison
from evaluation.cuda_graph_learning_probe import (
    STEPS, SIZES, MODES, GraphChunk, make_chunk, measure, check_chunk,
    scenario, signal_plan, validate_operands,
)
from evaluation.heterogeneous_learning_benchmark import learning_workload, condition
from evaluation.heterogeneous_circuit_benchmark import _sync
from evaluation.matched_neural_step_benchmark import _metadata


def numerical_summary(learner, row):
    """Fixed-size device-side equivalent of per-step numerical state checks.

    Include the pre-clipping finite flags separately, not a final-state-only
    proxy. Operand metadata is fixed by the capture. History shape and logical
    validity are checked independently in full traces and boundary states.
    """
    a,p,w,h,e,delta,finite_delta,finite_change,finite_budget=row
    g,c=learner.graph,learner.config
    traces=torch.isfinite(a).all() & (a>=0).all() & torch.isfinite(p).all() & (p>=0).all()
    weights=torch.isfinite(w).all() & (w>=0).all() & torch.where(
        g.is_inhibitory,w==g.weights_nS,(w>=c.weight_min)&(w<=c.weight_max)).all()
    elig=torch.isfinite(e).all()
    budget=weights.new_ones(())
    if e.numel():
        elig=elig & torch.where(g.is_inhibitory,e==0,True).all()
        if learner.budget is not None:
            totals=learner._incoming(w)
            tolerance=learner.budget*(16*torch.finfo(w.dtype).eps)
            budget=torch.isfinite(totals).all() & (totals-learner.budget<=tolerance).all()
    return torch.stack((finite_delta,finite_change,finite_budget,traces,weights,elig,budget))


def check_summary(flags):
    if flags.shape!=(STEPS,7) or flags.dtype!=torch.bool:
        raise ValueError("invalid ordered numerical validity flags")
    if not bool(flags.all()):
        raise ValueError("invalid intermediate learning state or update")


def check_compact(learner,mode,initial,full,compact,batch,logical_end):
    final,summary=compact
    flags=summary[0]
    check_summary(flags)
    check_summary(full[-1][0])
    if not torch.equal(flags,full[-1][0]):
        raise AssertionError("compact flags differ from full capture")
    expected=full[-2]
    check=comparison((*expected[:5],*expected[-3:]),(*final,*flags[-1,:3]))
    learner.validate(pack(final,mode),batch,logical_end)
    if not check["passed"]:
        raise AssertionError("compact final state differs from full capture")
    return {"passed":True,"max_abs_error":check["max_abs_error"],
            "changed_batch_edges":int((final[2]!=initial[2]).sum())}


def snapshot_bytes(outputs):
    return sum(x.numel()*x.element_size() for row in outputs for x in row)


@torch.no_grad()
def run(device,*,sizes=SIZES,runs=3):
    if device.type!="cuda" or not torch.cuda.is_available():
        raise RuntimeError("actual CUDA required; no fallback")
    if not sizes or len(sizes)>2 or len(set(sizes))!=len(sizes) or any(n<1 or n>65536 for n in sizes) or not 1<=runs<=5:
        raise ValueError("invalid bounded compact graph experiment")
    report={"benchmark_kind":"cuda_graph_compact_learning_v1","environment":_metadata(device),"rows":[],
            "limitations":["Pure learning only; not full recurrent circuit or checkpoint timing.",
            "Full and compact captures both evaluate seven ordered numerical flags per step. Full trace independently checked against original learner.",
            "Compact timing includes schedule validation, input copies, graph replay, output clones and host check of every flag. Initial/final boundary learner.validate checked separately.",
            "History metadata and future-spike constraints independently checked by original learner on full traces and boundaries. No production promotion or fallback."]}
    report["environment"]["cuda_device_name"]=torch.cuda.get_device_name(device)
    for n in sizes:
        base,_,reward,budget=learning_workload(n,STEPS,device)
        for mode in MODES:
            cfg,_=condition(base,reward,budget,mode)
            learner=cfg.learner()
            initial=unpack(learner.initial_state(1))
            if STEPS%learner.max_delay:
                raise ValueError("fixed graph probe requires aligned continuation")
            summarize=lambda row: numerical_summary(learner,row)
            full_chunk=make_chunk(learner,mode,cfg.dt_ms,summarize=summarize)
            compact_chunk=make_chunk(learner,mode,cfg.dt_ms,summarize=summarize,retain_intermediates=False)
            for period in (256,8):
                em1,r1=scenario(learner,mode,period)
                em2,r2=scenario(learner,mode,period,phase=1)
                plan=signal_plan(mode)
                template=(initial,em1,r1)
                def eager(init,em,reward):
                    validate_operands(init,em,reward,template,plan)
                    out=compact_chunk(init,em,reward)
                    check_summary(out[-1][0])
                    return out
                raw1=full_chunk(initial,em1,r1)
                prior=tuple(x.clone() for x in raw1[-2][:5])
                raw2=full_chunk(prior,em2,r2)
                cases=((initial,em1,r1),(prior,em2,r2))
                for i,((init,em,r),raw) in enumerate(zip(cases,(raw1,raw2),strict=True)):
                    learner.validate(pack(init,mode),em.shape[1],i*STEPS)
                    if not check_chunk(learner,mode,cfg.dt_ms,init,em,r,raw[:-1],start=i*STEPS)["passed"]:
                        raise AssertionError("eager full trajectory rejected")
                    check_compact(learner,mode,init,raw,eager(init,em,r),em.shape[1],(i+1)*STEPS)
                # Keep only independent compact snapshots for parity across
                # captures; full states checked before discarding.
                expected=[(tuple(x.clone() for x in raw[-2][:5]),(raw[-1][0].clone(),))
                          for raw in (raw1,raw2)]
                full_bytes=snapshot_bytes(raw1)
                compact_bytes=snapshot_bytes(expected[0])
                del raw1,raw2,raw
                row={"neurons":n,"edges":learner.graph.edge_count,"mode":mode,"period":period,
                     "steps":STEPS,"batch":1,"full_snapshot_bytes":full_bytes,"compact_snapshot_bytes":compact_bytes,
                     "eager_compact":measure(eager,cases,device,runs)}
                graph=checked=got1=got2=got=final=flags=None
                try:
                    for name,chunk in (("full",full_chunk),("compact",compact_chunk)):
                        _sync(device)
                        baseline=torch.cuda.memory_allocated(device)
                        torch.cuda.reset_peak_memory_stats(device)
                        start=time.perf_counter()
                        graph=GraphChunk(chunk,initial,em1,r1,plan)
                        _sync(device)
                        capture=time.perf_counter()-start
                        def checked(*operands):
                            got=graph(*operands)
                            check_summary(got[-1][0])
                            return got
                        got1=checked(*cases[0]); got2=checked(*cases[1])
                        parity=[]
                        for i,((init,em,r),got,ref) in enumerate(zip(cases,(got1,got2),expected,strict=True)):
                            trajectory_check=None
                            if name=="full":
                                trajectory_check=check_chunk(learner,mode,cfg.dt_ms,init,em,r,got[:-1],start=i*STEPS)
                                if not trajectory_check["passed"]:
                                    raise AssertionError("full graph trajectory rejected")
                                final,flags=got[-2][:5],got[-1][0]
                            else:
                                final,flags=got[0],got[-1][0]
                            if not torch.equal(ref[-1][0],flags):
                                raise AssertionError("ordered validity flag mismatch")
                            result=comparison((*ref[0],*ref[-1][0][-1,:3]),(*final,*flags[-1,:3]))
                            if not result["passed"]:
                                raise AssertionError("final graph state rejected")
                            learner.validate(pack(final,mode),em.shape[1],(i+1)*STEPS)
                            parity.append({"final":result,"full_trace":trajectory_check,"ordered_flags":True})
                        del got1,got2,got,final,flags
                        before=graph.replays
                        timing=measure(checked,cases,device,runs)
                        if graph.replays-before!=len(cases)*runs:
                            raise AssertionError("graph replay count mismatch")
                        row[name]={"timing":timing,"parity":parity,"capture_seconds":capture,
                                   "replays":graph.replays,"peak_increment_bytes":torch.cuda.max_memory_allocated(device)-baseline}
                        del checked,graph
                    row["status"]="graph_ok"
                    row["compact_vs_full"]=row["full"]["timing"]["median_seconds"]/row["compact"]["timing"]["median_seconds"]
                    row["compact_vs_eager"]=row["eager_compact"]["median_seconds"]/row["compact"]["timing"]["median_seconds"]
                except Exception as exc:
                    row["status"]="graph_error"
                    row["diagnostic"]=f"{type(exc).__name__}: {str(exc)[:1600]}"
                    # Never expose uncertified graph timing from a partial row.
                    row.pop("full",None); row.pop("compact",None)
                finally:
                    # Drop any surviving capture or snapshots after a rejected row.
                    graph=checked=got1=got2=got=final=flags=None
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
