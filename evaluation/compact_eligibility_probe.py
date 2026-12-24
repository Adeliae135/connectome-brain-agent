"""Static excitatory-only eligibility experiment; no production changes."""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import statistics
import time
import torch

from core.compiled_dynamics import CompiledDynamics
from core.compiled_plasticity import make_kernel, unpack, pack
from evaluation.compiled_plasticity_probe import (
    SIZES, STEPS, inputs, comparison, reference, trajectory,
)
from evaluation.heterogeneous_learning_benchmark import learning_workload, condition
from evaluation.heterogeneous_circuit_benchmark import _sync
from evaluation.matched_neural_step_benchmark import _metadata

MODES=("reward_zero","reward_active","competitive_zero","competitive_active")


class EligibilityLayout:
    """Native inhibited eligibility is always zero after an update.

    Keep stable excitatory indices. Only accept native checkpoints that
    can be represented exactly (including the sign of inhibited zero).
    No change to native weight, trace, history or reduction order.
    """
    def __init__(self, learner):
        self.exc=(~learner.graph.is_inhibitory).nonzero(as_tuple=True)[0]
        self.inh=learner.graph.is_inhibitory.nonzero(as_tuple=True)[0]
        self.edges=learner.graph.edge_count

    def compress(self, values):
        a,p,w,h,e=values
        if e.ndim!=2 or e.shape!=w.shape or e.shape[1]!=self.edges:
            raise ValueError("native eligibility shape mismatch")
        inhibited=e.index_select(1,self.inh)
        if not bool((inhibited==0).all() & ~torch.signbit(inhibited).any()):
            raise ValueError("inhibited eligibility is not exactly positive zero")
        return a,p,w,h,e.index_select(1,self.exc)

    def expand(self, values):
        a,p,w,h,e=values
        return a,p,w,h,torch.zeros_like(w).index_copy(1,self.exc,e)

    def sizes(self, batch, dtype):
        item=torch.empty((),dtype=dtype).element_size()
        return {"edge_count":self.edges,"excitatory_edges":self.exc.numel(),
                "full_eligibility_bytes":batch*self.edges*item,
                "compact_eligibility_bytes":batch*self.exc.numel()*item,
                "layout_index_bytes":sum(t.numel()*t.element_size() for t in (self.exc,self.inh))}


def make_compact_kernel(learner, mode, dt, layout):
    g,p=learner.graph,learner.reward_parameters
    da,dp,de=(math.exp(-dt/tau) for tau in (p.tau_plus_ms,p.tau_minus_ms,p.tau_eligibility_ms))
    has_inhibitory=layout.inh.numel()>0

    def step(emitted,arrival,post,weights,history,eligibility,slots,write,modulator):
        event=history.permute(1,0,2)[:,slots,g.pre_indices].to(g.dtype)
        spikes=emitted.to(g.dtype)
        a=arrival*da
        p_trace=post*dp
        # Compute the original full delta (including inhibited edges) so
        # overflow is never hidden by compact eligibility.
        delta=(p.a_plus*a*spikes.index_select(1,g.post_indices)
               -p.a_minus*p_trace.index_select(1,g.post_indices)*event)
        e=eligibility*de+delta.index_select(1,layout.exc)
        valid_change=valid_budget=delta.new_ones((),dtype=torch.bool)
        if mode.endswith("_active"):
            factor=p.learning_rate*modulator.unsqueeze(1)
            change=factor*e
            valid_change=torch.isfinite(change).all()
            if has_inhibitory:
                # The dense implementation forms change for inhibited zero
                # eligibility too: inf*0 is invalid even if weights are fixed.
                valid_change=valid_change & torch.isfinite(factor*0.).all()
            exc_weights=(weights.index_select(1,layout.exc)+change).clamp(p.weight_min,p.weight_max)
            weights=weights.index_copy(1,layout.exc,exc_weights)
            if learner.budget is not None:
                weights,valid_budget=learner._apply_budget_unchecked(weights,modulator)
        new_history=history.index_copy(0,write,emitted.unsqueeze(0))
        return a+event,p_trace+spikes,weights,new_history,e,delta,torch.isfinite(delta).all(),valid_change,valid_budget
    return step


def check_trajectory(learner,mode,dt,call,layout,initial,seq):
    ref=initial
    got=layout.compress(initial)
    largest=0.
    exact=True
    for t,(spikes,slots,write,reward) in enumerate(seq):
        expected=reference(learner,mode,dt,spikes,ref,t,reward)
        actual=call(spikes,*got,slots,write,reward)
        native=(*layout.expand(actual[:5]),*actual[5:])
        check=comparison(expected,native)
        if not check["passed"]:
            raise AssertionError(f"compact eligibility numerical parity rejected at step {t}: {check}")
        exact=exact and all(torch.equal(a,b) and (not a.is_floating_point() or torch.equal(torch.signbit(a),torch.signbit(b)))
                            for a,b in zip(expected,native,strict=True))
        largest=max(largest,check["max_abs_error"])
        ref,got=expected[:5],actual[:5]
        learner.validate(pack(ref,mode),spikes.shape[0],t+1)
        learner.validate(pack(native[:5],mode),spikes.shape[0],t+1)
    return {"passed":True,"exact_signed_bits":exact,"max_abs_error":largest}


def measure_chunk(call, initial, seq, device, runs, layout=None):
    # Time one native-to-native chunk including compression and expansion;
    # actual native learner validation is performed independently above.
    samples=[]
    for _ in range(runs):
        _sync(device);start=time.perf_counter()
        values=initial if layout is None else layout.compress(initial)
        for spikes,slots,write,reward in seq:
            values=call(spikes,*values,slots,write,reward)[:5]
        if layout is not None:
            values=layout.expand(values)
        _sync(device);samples.append(time.perf_counter()-start)
    median=statistics.median(samples)
    return {"median_seconds":median,"samples_seconds":samples,"steps_per_second":len(seq)/median}


@torch.no_grad()
def run(device,*,sizes=SIZES,runs=3):
    if not sizes or len(sizes)>2 or len(set(sizes))!=len(sizes) or any(n<1 or n>65536 for n in sizes) or not 1<=runs<=3:
        raise ValueError("invalid bounded compact eligibility experiment")
    if device.type=="cuda" and not torch.cuda.is_available() or device.type=="mps" and not torch.backends.mps.is_available():
        raise RuntimeError("requested accelerator unavailable; no fallback")
    import torch._dynamo as dynamo
    report={"benchmark_kind":"compact_eligibility_v1","environment":_metadata(device),"rows":[],
            "limitations":["Isolated learning state; no recurrent projection/dynamics/boundary validation timing.",
            "Full edge deltas, traces, weights, history and budget sums are retained.",
            "Native-to-native timing includes compact conversion, all flags and full output; only eligibility state is smaller.",
            "Separate eager and actual precision-compiled baselines; no speed on rejected candidate.",
            "Index layout bytes separately reported; no total memory or cognition claim."]}
    if device.type=="cuda":
        report["environment"]["cuda_device_name"]=torch.cuda.get_device_name(device)
    for n in sizes:
        base,_,rewards,budget=learning_workload(n,STEPS,device)
        for mode in MODES:
            cfg,_=condition(base,rewards,budget,mode.split("_")[0])
            learner=cfg.learner(); initial=unpack(learner.initial_state(1))
            layout=EligibilityLayout(learner)
            native=make_kernel(learner,mode,cfg.dt_ms)
            compact=make_compact_kernel(learner,mode,cfg.dt_ms,layout)
            dynamo.reset()
            nc=CompiledDynamics(native,emulate_precision_casts=True)
            cc=CompiledDynamics(compact,emulate_precision_casts=True)
            for period in (256,8):
                seq=tuple(inputs(learner,mode,period))
                if not trajectory(learner,mode,cfg.dt_ms,native,initial,seq)["passed"]:
                    raise AssertionError("native eager baseline rejected")
                row={"neurons":n,"mode":mode,"period":period,"steps":STEPS,"layout":layout.sizes(1,learner.graph.dtype),
                     "eager_native":measure_chunk(native,initial,seq,device,runs)}
                try:
                    row["eager_parity"]=check_trajectory(learner,mode,cfg.dt_ms,compact,layout,initial,seq)
                    row["eager_compact"]=measure_chunk(compact,initial,seq,device,runs,layout)
                    row["eager_speedup"]=row["eager_native"]["median_seconds"]/row["eager_compact"]["median_seconds"]
                except Exception as exc:
                    row["eager_diagnostic"]=f"{type(exc).__name__}: {str(exc)[:1200]}"
                try:
                    with nc.guard(),cc.guard():
                        ref=trajectory(learner,mode,cfg.dt_ms,nc,initial,seq)
                        if not ref["passed"]:
                            raise AssertionError("native compiler parity rejected")
                        parity=check_trajectory(learner,mode,cfg.dt_ms,cc,layout,initial,seq)
                        before=[nc.backend_compile_calls,cc.backend_compile_calls]
                        if min(before)<1:
                            raise AssertionError("required compiler not invoked")
                        nt=measure_chunk(nc,initial,seq,device,runs)
                        ct=measure_chunk(cc,initial,seq,device,runs,layout)
                        if before!=[nc.backend_compile_calls,cc.backend_compile_calls]:
                            raise AssertionError("warm recompile")
                        row.update(compiled_native=nt,compiled_compact=ct,compiled_parity=parity,
                                   native_compiled_parity=ref,compile_calls=before,warm_recompile=False,
                                   compiled_speedup=nt["median_seconds"]/ct["median_seconds"])
                except Exception as exc:
                    row["compiled_diagnostic"]=f"{type(exc).__name__}: {str(exc)[:1200]}"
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
