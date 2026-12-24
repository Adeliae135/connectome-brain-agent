"""Measure exact event-selected delta work, including guard and dense output.

This is an evaluation-only path. Other learning state remains dense; sparse
selection cannot skip trace decay, delayed eligibility or budget checks.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import torch

from core.compiled_dynamics import CompiledDynamics
from core.compiled_plasticity import make_kernel, pack, unpack, finish
from evaluation.compiled_plasticity_probe import (
    MODES, SIZES, STEPS, inputs, reference, trajectory, measure,
)
from evaluation.heterogeneous_learning_benchmark import learning_workload, condition
from evaluation.matched_neural_step_benchmark import _metadata


def event_delta(learner, arrival, post_trace, emitted, arrived):
    """Return full exact delta, whether sparse math was used, and support.

    For nonnegative, finite decayed traces and coefficients in [0,1], both
    first multiplications are finite. Inactive edges have +0 - +0 = +0.
    Reject negative zero, invalid traces and unsafe coefficients from this
    fast path, then compute the original dense expression (not masked
    finite checks). An arbitrary restored state need not satisfy the proof.
    """
    g, p = learner.graph, learner.config
    post_event = emitted.index_select(1, g.post_indices)
    support = arrived | post_event
    safe_coefficients = all(math.isfinite(x) and 0 <= x <= 1 and math.copysign(1., x) > 0
                            for x in (p.a_plus, p.a_minus))
    if safe_coefficients and bool(
        torch.isfinite(arrival).all() & torch.isfinite(post_trace).all()
        & ~torch.signbit(arrival).any() & ~torch.signbit(post_trace).any()
    ):
        rows, edges = support.nonzero(as_tuple=True)
        posts = g.post_indices.index_select(0, edges)
        value = (p.a_plus * arrival[rows, edges] * post_event[rows, edges].to(g.dtype)
                 - p.a_minus * post_trace[rows, posts] * arrived[rows, edges].to(g.dtype))
        delta = torch.zeros_like(arrival)
        delta[rows, edges] = value
        return delta, True, support
    delta = (p.a_plus * arrival * post_event.to(g.dtype)
             - p.a_minus * post_trace.index_select(1, g.post_indices) * arrived.to(g.dtype))
    return delta, False, support


def sparse_kernel(learner, mode, dt, *, observe=None):
    g, p = learner.graph, learner.config
    da, dp = math.exp(-dt/p.tau_plus_ms), math.exp(-dt/p.tau_minus_ms)

    def step(emitted, arrival_trace, post_trace, weights, history, eligibility,
             slots, write, modulator):
        state = pack((arrival_trace, post_trace, weights, history, eligibility), mode)
        arrived = history.permute(1,0,2)[:, slots, g.pre_indices]
        a, post = arrival_trace * da, post_trace * dp
        delta, sparse, support = event_delta(learner, a, post, emitted, arrived)
        if observe is not None:
            # Diagnostic only; never include counting synchronizations in timing.
            observe(sparse, int(support.sum()), support.numel(), int((delta != 0).sum()))
        new_history = history.index_copy(0, write, emitted.unsqueeze(0))
        return finish(learner, mode, state, a+arrived.to(g.dtype), post+emitted.to(g.dtype),
                      delta, new_history, dt, modulator)
    return step


def exact_trajectory(learner, mode, dt, initial, seq):
    ref = got = initial
    counts = []
    candidate = sparse_kernel(learner, mode, dt, observe=lambda *row: counts.append(row))
    for t, (spikes, slots, write, reward) in enumerate(seq):
        expected = reference(learner, mode, dt, spikes, ref, t, reward)
        actual = candidate(spikes, *got, slots, write, reward)
        for a,b in zip(expected,actual,strict=True):
            if not torch.equal(a,b) or (a.is_floating_point() and not torch.equal(torch.signbit(a),torch.signbit(b))):
                raise AssertionError(f"sparse exact trajectory differs at step {t}")
        if not all(bool(x) for x in actual[-3:]):
            raise AssertionError("invalid intermediate flags")
        ref,got = expected[:5],actual[:5]
        learner.validate(pack(ref, mode), spikes.shape[0], t+1)
        learner.validate(pack(got, mode), spikes.shape[0], t+1)
    dense = sum(row[2] for row in counts)
    selected = sum(row[1] for row in counts)
    return {"passed": True, "exact_signed_zero": True,
            "sparse_steps": sum(row[0] for row in counts), "dense_visits": dense,
            "selected_visits": selected, "selected_fraction": selected/dense if dense else 0.,
            "nonzero_delta": sum(row[3] for row in counts)}


@torch.no_grad()
def run(device, *, sizes=SIZES, runs=3):
    if not sizes or len(sizes)>2 or len(set(sizes))!=len(sizes) or any(n<1 or n>65536 for n in sizes) or not 1<=runs<=3:
        raise ValueError("invalid bounded sparse experiment")
    if device.type=="cuda" and not torch.cuda.is_available() or device.type=="mps" and not torch.backends.mps.is_available():
        raise RuntimeError("requested accelerator unavailable; no fallback")
    import torch._dynamo as dynamo
    report={"benchmark_kind":"event_selected_plasticity_v1","environment":_metadata(device),"rows":[],
            "limitations":["Isolated learning state, no recurrent projection, dynamics or boundary cost.",
             "Only delta arithmetic uses selected edges; traces and eligibility still evolve densely.",
             "Support selection, finite/sign proof and full delta allocation are timed.",
             "Actual sparse selection may cost more than dense compiled math; no automatic production selection."]}
    if device.type=="cuda":
        report["environment"]["cuda_device_name"]=torch.cuda.get_device_name(device)
    for n in sizes:
        base,_,rewards,budget=learning_workload(n,STEPS,device)
        for mode in MODES:
            cfg,_=condition(base,rewards,budget,mode.split("_")[0])
            learner=cfg.learner()
            initial=unpack(learner.initial_state(1))
            dense=make_kernel(learner,mode,cfg.dt_ms)
            dynamo.reset()
            compiled=CompiledDynamics(dense,emulate_precision_casts=True)
            for period in (256,8):
                seq=tuple(inputs(learner,mode,period))
                if not trajectory(learner,mode,cfg.dt_ms,dense,initial,seq)["passed"]:
                    raise AssertionError("dense baseline rejected")
                row={"neurons":n,"edges":cfg.connectivity.edge_count,"mode":mode,"period":period,
                     "steps":STEPS,"dense":measure(dense,initial,seq,device,runs)}
                try:
                    row["parity"]=exact_trajectory(learner,mode,cfg.dt_ms,initial,seq)
                    if row["parity"]["sparse_steps"]!=STEPS:
                        raise AssertionError("ordinary workload unexpectedly used dense guard fallback")
                    row["sparse"]=measure(sparse_kernel(learner,mode,cfg.dt_ms),initial,seq,device,runs)
                    row["sparse_vs_dense"]=row["dense"]["median_seconds"]/row["sparse"]["median_seconds"]
                    row["status"]="sparse_ok"
                except Exception as exc:
                    row["status"]="sparse_rejected"
                    row["diagnostic"]=f"{type(exc).__name__}: {str(exc)[:1600]}"
                try:
                    with compiled.guard():
                        check=trajectory(learner,mode,cfg.dt_ms,compiled,initial,seq)
                        if not check["passed"] or compiled.backend_compile_calls<1:
                            raise AssertionError("compiled baseline did not pass parity/actual compilation")
                        before=compiled.backend_compile_calls
                        timing=measure(compiled,initial,seq,device,runs)
                        if before!=compiled.backend_compile_calls:
                            raise AssertionError("compiled baseline recompiled during timing")
                        row["compiled"]=timing
                        row["compiled_parity"]=check
                        row["compiled_calls"]=before
                        if row["status"]=="sparse_ok":
                            row["sparse_vs_compiled"]=timing["median_seconds"]/row["sparse"]["median_seconds"]
                except Exception as exc:
                    row["compiled_diagnostic"]=f"{type(exc).__name__}: {str(exc)[:1600]}"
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
    a.output.parent.mkdir(exist_ok=True,parents=True)
    a.output.write_text(json.dumps(d,indent=2,allow_nan=False)+"\n")
    print(json.dumps(d,allow_nan=False))


if __name__=="__main__":
    main()
