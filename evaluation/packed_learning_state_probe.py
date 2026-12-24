"""Exact implicit arrival/eligibility packing probe; no production capacity change."""
from __future__ import annotations
import argparse
import json
import math
from pathlib import Path
import statistics
import time
import torch

from core.compiled_plasticity import make_kernel,pack,unpack,plasticity_valid
from core.delayed_three_factor_stdp import DelayedThreeFactorSTDP
from core.delayed_pair_stdp import MAX_PLASTICITY_ELEMENTS
from evaluation.compiled_plasticity_probe import inputs,reference,comparison,STEPS
from evaluation.heterogeneous_learning_benchmark import learning_workload,condition
from evaluation.heterogeneous_circuit_benchmark import _sync
from evaluation.matched_neural_step_benchmark import _metadata

MODES=("reward_zero","reward_active","competitive_zero","competitive_active")


def exact(a,b):
    return torch.equal(a,b) and (not a.is_floating_point() or torch.equal(torch.signbit(a),torch.signbit(b)))


class PackedLayout:
    """Dense delay/source trace table + excitatory-only eligibility.

    Derive edge arrival lookup from shared native delay/pre indexes on
    demand; no persistent per-edge arrival group map. Excitatory indices
    are int32, converted only for operations that require int64; the
    experimental mask mode stores no excitatory index.
    """
    def __init__(self,learner,*,index_mode="index"):
        if not isinstance(learner,DelayedThreeFactorSTDP):
            raise TypeError("packed probe requires three-factor learner")
        self.learner=learner
        g=learner.graph
        self.n,self.d,self.edges=g.n_pre,learner.max_delay,g.edge_count
        if max(self.n*self.d,self.edges)>torch.iinfo(torch.int32).max:
            raise ValueError("packed index domain exceeds int32")
        # This is the existing native reference delay cache, not a second copy.
        if learner._delay_tensor is None:
            learner._delay_tensor=torch.tensor(learner.delays,device=g.device,dtype=torch.int64)
        self.delay=learner._delay_tensor
        self.delay_ids=torch.arange(1,self.d+1,device=g.device,dtype=torch.int64)
        if index_mode not in ("index","mask"):
            raise ValueError("unknown eligibility index mode")
        self.index_mode=index_mode
        self.exc=(~g.is_inhibitory).nonzero(as_tuple=True)[0].to(torch.int32) if index_mode=="index" else None
        self.exc_count=self.exc.numel() if self.exc is not None else int((~g.is_inhibitory).sum())
        self.has_inhibitory=self.exc_count!=self.edges

    def resolve_exc(self):
        return self.exc

    def select_exc(self,value,resolved=None):
        if resolved is None: resolved=self.resolve_exc()
        if resolved is not None:
            return value.index_select(1,resolved)
        if self.exc_count==0:
            return value[:, :0].clone()
        if self.exc_count==self.edges:
            return value.clone()
        return value.masked_select(~self.learner.graph.is_inhibitory).reshape(value.shape[0],self.exc_count)

    def write_exc(self,value,selected,resolved=None):
        if resolved is None: resolved=self.resolve_exc()
        if resolved is not None:
            return value.index_copy(1,resolved.to(torch.int64),selected)
        if self.exc_count==0:
            return value.clone()
        if self.exc_count==self.edges:
            return selected.clone()
        return value.masked_scatter(~self.learner.graph.is_inhibitory,selected.reshape(-1))

    def key(self):
        return (self.delay-1)*self.n+self.learner.graph.pre_indices

    def compress(self,values):
        a,p,w,h,e=values
        g=self.learner.graph
        if a.shape!=w.shape or e.shape!=w.shape or a.ndim!=2 or a.shape[1]!=self.edges:
            raise ValueError("native arrival/eligibility shape mismatch")
        key=self.key()
        # Duplicate writes are acceptable only when all same-key values
        # match exactly. Expand and check all entries, including zero sign.
        table=a.new_zeros((a.shape[0],self.d*self.n))
        table.scatter_(1,key[None,:].expand(a.shape[0],-1),a)
        expanded=table.index_select(1,key)
        factorable=(expanded==a).all() & (torch.signbit(expanded)==torch.signbit(a)).all()
        inhibited_zero=torch.where(g.is_inhibitory,(e==0)&~torch.signbit(e),True).all()
        if not bool(factorable & inhibited_zero):
            if not bool(factorable):
                raise ValueError("native arrival traces are not exactly factorable")
            raise ValueError("inhibited eligibility is not exactly positive zero")
        return table,p,w,h,self.select_exc(e)

    def expand(self,values):
        a,p,w,h,e=values
        return a.index_select(1,self.key()),p,w,h,self.write_exc(torch.zeros_like(w),e)

    def sizes(self,native,packed):
        nb=sum(t.numel()*t.element_size() for t in native)
        pb=sum(t.numel()*t.element_size() for t in packed)
        static=sum(t.numel()*t.element_size() for t in (self.exc,self.delay_ids) if t is not None)
        return {"native_state_elements":sum(t.numel() for t in native),
                "packed_state_elements":sum(t.numel() for t in packed),
                "native_state_bytes":nb,"packed_state_bytes":pb,
                "extra_static_index_bytes":static,"packed_plus_extra_indices_bytes":pb+static,
                "shared_native_delay_index_bytes":self.delay.numel()*self.delay.element_size(),
                "excitatory_edges":self.exc_count,"delay_source_slots":self.d*self.n,
                "native_arrival_bytes":native[0].numel()*native[0].element_size(),
                "packed_arrival_bytes":packed[0].numel()*packed[0].element_size(),
                "native_eligibility_bytes":native[4].numel()*native[4].element_size(),
                "packed_eligibility_bytes":packed[4].numel()*packed[4].element_size()}


def packed_kernel(learner,mode,dt,layout):
    g,p=learner.graph,learner.reward_parameters
    da,dp,de=(math.exp(-dt/tau) for tau in (p.tau_plus_ms,p.tau_minus_ms,p.tau_eligibility_ms))
    def step(emitted,arrival,post,weights,history,eligibility,slots,write,modulator):
        # Native slots are already precomputed in the matched input. Delay
        # table order is 1..D, each row stores its matching source trace.
        delay_slots=(write-layout.delay_ids).remainder(layout.d)
        events=history.index_select(0,delay_slots).permute(1,0,2).reshape(arrival.shape).to(g.dtype)
        event_edge=history.permute(1,0,2)[:,slots,g.pre_indices].to(g.dtype)
        a=arrival*da
        pt=post*dp
        spikes=emitted.to(g.dtype)
        delay_index=(write-slots-1).remainder(layout.d)
        a_edge=a.reshape(a.shape[0],layout.d,layout.n)[:,delay_index,g.pre_indices]
        # Preserve full edge delta, even inhibited entries, to retain overflow checks.
        delta=p.a_plus*a_edge*spikes.index_select(1,g.post_indices)-p.a_minus*pt.index_select(1,g.post_indices)*event_edge
        resolved=layout.resolve_exc()
        e=eligibility*de+layout.select_exc(delta,resolved)
        valid_change=valid_budget=delta.new_ones((),dtype=torch.bool)
        if mode.endswith("_active"):
            factor=p.learning_rate*modulator.unsqueeze(1)
            change=factor*e
            valid_change=torch.isfinite(change).all()
            if layout.has_inhibitory:
                valid_change=valid_change & torch.isfinite(factor*0.).all()
            new=(layout.select_exc(weights,resolved)+change).clamp(p.weight_min,p.weight_max)
            weights=layout.write_exc(weights,new,resolved)
            if learner.budget is not None:
                weights,valid_budget=learner._apply_budget_unchecked(weights,modulator)
        h=history.index_copy(0,write,emitted.unsqueeze(0))
        updated=pack((a+events,pt+spikes,weights,h,e),mode)
        # Same compact state predicates as the previously tested layouts.
        valid=plasticity_valid(learner,updated,weights_changed=not mode.endswith("_zero"),compact_eligibility=True)
        finite_delta=torch.isfinite(delta).all()
        return (*unpack(updated),delta,finite_delta,valid_change,valid_budget,valid)
    return step


def check(learner,mode,dt,native,packed,layout,initial,seq):
    got=layout.compress(initial)
    ref=initial
    max_error=0.
    exact_bits=True
    restored=False
    for t,(spikes,slots,write,reward) in enumerate(seq):
        expected=reference(learner,mode,dt,spikes,ref,t,reward)
        baseline=native(spikes,*ref,slots,write,reward)
        if len(baseline)==10:
            if not bool(baseline[9]): raise AssertionError("native fused validity failed")
            baseline=baseline[:9]
        candidate=packed(spikes,*got,slots,write,reward)
        actual=(*layout.expand(candidate[:5]),*candidate[5:9])
        for other in (baseline,actual):
            c=comparison(expected,other)
            if not c["passed"]:
                raise AssertionError(f"packed state parity rejected at step {t}")
            max_error=max(max_error,c["max_abs_error"])
        if not bool(candidate[9]):
            raise AssertionError("packed state validation failed")
        exact_bits=exact_bits and all(exact(a,b) for a,b in zip(expected,actual,strict=True))
        ref,got=expected[:5],candidate[:5]
        learner.validate(pack(ref,mode),spikes.shape[0],t+1)
        learner.validate(pack(actual[:5],mode),spikes.shape[0],t+1)
        if t+1==len(seq)//2:
            # Native tensor boundary round trip; no new checkpoint schema.
            got=layout.compress(tuple(x.clone() for x in actual[:5]))
            if not all(exact(a,b) for a,b in zip(actual[:5],layout.expand(got),strict=True)):
                raise AssertionError("packed native boundary mismatch")
            restored=True
    if not restored: raise AssertionError("native boundary not tested")
    return {"passed":True,"exact_signed_bits":exact_bits,"max_abs_error":max_error,
            "native_boundary_roundtrip":"passed","changed_batch_edges":int((ref[2]!=initial[2]).sum())}


def measure(call,initial,seq,device,runs,*,layout=None):
    samples=[]
    for _ in range(runs):
        _sync(device);begin=time.perf_counter()
        values=initial if layout is None else layout.compress(initial)
        for spikes,slots,write,reward in seq:
            result=call(spikes,*values,slots,write,reward)
            # Same numerical checks included in each timed branch.
            if len(result)==10:
                valid=result[9]
            else:
                valid=plasticity_valid(call.learner,pack(result[:5],call.mode),
                        weights_changed=not call.mode.endswith("_zero"))
            if not bool(valid & result[6] & result[7] & result[8]):
                raise AssertionError("timed intermediate validity failed")
            values=result[:5]
        if layout is not None: values=layout.expand(values)
        _sync(device);samples.append(time.perf_counter()-begin)
    seconds=statistics.median(samples)
    return {"median_seconds":seconds,"samples_seconds":samples,"steps_per_second":len(seq)/seconds}


@torch.no_grad()
def run(device,*,sizes=(65536,131072),modes=MODES,runs=2):
    if not sizes or len(sizes)>2 or len(set(sizes))!=len(sizes) or any(type(n) is not int or not 1<=n<=131072 for n in sizes):
        raise ValueError("probe size outside native bounded comparison")
    if not modes or len(set(modes))!=len(modes) or any(m not in MODES for m in modes):
        raise ValueError("invalid modes")
    if type(runs) is not int or not 1<=runs<=3: raise ValueError("invalid runs")
    if device.type not in ("cpu","mps") or (device.type=="mps" and not torch.backends.mps.is_available()):
        raise RuntimeError("requested device unsupported; no fallback")
    report={"benchmark_kind":"implicit_packed_learning_state_v1","environment":_metadata(device),
            "native_element_limit":MAX_PLASTICITY_ELEMENTS,"rows":[],
            "limitations":["Isolated three-factor tensor state; not whole circuit speed or biological validation.",
                           "Native-to-native chunk timings include compression/expansion, flags and state checks.",
                           "Counts include all mutable state tensors and additional static int32 excitatory indices; shared native delay cache separately.",
                           "Transient indexing, allocator and graph memory excluded; no change to native capacity guard or checkpoint schema.",
                           "262144-element feasibility is an extrapolation from measured excitatory ratio; not a large-state runtime or permission to bypass the guard."]}
    for n in sizes:
        base,_,reward,budget=learning_workload(n,STEPS,device)
        for mode in modes:
            cfg,_=condition(base,reward,budget,mode.split("_")[0])
            learner=cfg.learner()
            initial=unpack(learner.initial_state(1))
            layout=PackedLayout(learner)
            native=make_kernel(learner,mode,cfg.dt_ms)
            native.learner,native.mode=learner,mode
            candidate=packed_kernel(learner,mode,cfg.dt_ms,layout)
            stats=layout.sizes(initial,layout.compress(initial))
            # Native graph mean degree and delay domain fixed by workload.
            excit_ratio=stats["excitatory_edges"]/layout.edges if layout.edges else 0.
            n_large=262144
            estimated_exc=round(excit_ratio*n_large*16)
            estimated_elements=n_large*(16+1+2*layout.d)+estimated_exc
            for period in (256,8):
                seq=tuple(inputs(learner,mode,period))
                result=check(learner,mode,cfg.dt_ms,native,candidate,layout,initial,seq)
                nt=measure(native,initial,seq,device,runs)
                pt=measure(candidate,initial,seq,device,runs,layout=layout)
                report["rows"].append({"neurons":n,"mode":mode,"period":period,"steps":STEPS,
                    "layout":stats,"parity":result,"native":nt,"packed":pt,
                    "speedup":pt["steps_per_second"]/nt["steps_per_second"],
                    "estimated_262144_packed_elements":estimated_elements})
    return report


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--device",choices=("cpu","mps"),required=True)
    p.add_argument("--sizes",nargs="+",type=int,default=(65536,131072))
    p.add_argument("--runs",type=int,default=2)
    p.add_argument("--output",type=Path,required=True)
    a=p.parse_args()
    torch.set_num_threads(2)
    r=run(torch.device(a.device),sizes=a.sizes,runs=a.runs)
    a.output.parent.mkdir(parents=True,exist_ok=True)
    out=json.dumps(r,indent=2,allow_nan=False)
    a.output.write_text(out+"\n",encoding="utf-8")
    print(out)


if __name__=="__main__":
    main()
