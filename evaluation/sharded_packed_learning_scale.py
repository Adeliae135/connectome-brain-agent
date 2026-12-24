"""Isolated packed learning beyond native monolithic capacity.

Independent native references own disjoint postsynaptic targets. No full
native state is constructed above its existing cap; production code is
unchanged. The packed representation has its own explicit same-size guard.
"""
from __future__ import annotations
import argparse
import gc
import json
import math
from pathlib import Path
import statistics
import time
from dataclasses import dataclass

import torch

from core.compiled_plasticity import pack,unpack,plasticity_valid
from core.delayed_pair_stdp import MAX_PLASTICITY_ELEMENTS
from core.delayed_three_factor_stdp import DelayedThreeFactorSTDP
from core.sparse_connectivity import SparseConnectivity
from evaluation.relative_packed_learning_probe import RelativePackedLayout
from evaluation.packed_learning_state_probe import packed_kernel,exact
from evaluation.compiled_plasticity_probe import inputs,reference,comparison,STEPS
from evaluation.heterogeneous_learning_benchmark import learning_workload,condition
from evaluation.heterogeneous_circuit_benchmark import _sync
from evaluation.large_circuit_projection_scaling import preflight
from evaluation.matched_neural_step_benchmark import _metadata

MODE="competitive_active"
MAX_NEURONS=262144
# Bound reference duplication as well as each individual native state.
MAX_VALIDATION_ELEMENTS=30_000_000


def native_elements(n,edges,d):
    return 3*edges+n+d*n


def packed_elements(n,edges,exc,d):
    return edges+exc+n+2*d*n


def make_packed_initial(learner,layout):
    g=learner.graph
    count=packed_elements(g.n_pre,g.edge_count,layout.exc_count,learner.max_delay)
    if count>MAX_PLASTICITY_ELEMENTS:
        raise ValueError("packed state exceeds independent element limit")
    n,d=g.n_pre,learner.max_delay
    values=(g.weights_nS.new_zeros((1,d*n)),g.weights_nS.new_zeros((1,n)),
            g.weights_nS[None,:].clone(),torch.zeros((d,1,n),device=g.device,dtype=torch.bool),
            g.weights_nS.new_zeros((1,layout.exc_count)))
    validate_packed(learner,layout,values,0)
    return values


def validate_packed(learner,layout,values,step):
    g=learner.graph
    n,d,e=g.n_pre,learner.max_delay,g.edge_count
    if type(step) is not int or step<0 or len(values)!=5:
        raise ValueError("invalid packed logical state")
    shapes=((1,d*n),(1,n),(1,e),(d,1,n),(1,layout.exc_count))
    if packed_elements(n,e,layout.exc_count,d)>MAX_PLASTICITY_ELEMENTS:
        raise ValueError("packed state exceeds independent element limit")
    for i,(v,shape) in enumerate(zip(values,shapes,strict=True)):
        if v.shape!=shape or v.device!=g.device or v.dtype!=(torch.bool if i==3 else g.dtype):
            raise ValueError("packed state metadata mismatch")
    if step<d and bool(values[3][step:].any()):
        raise ValueError("packed history contains future spikes")
    if not bool(plasticity_valid(learner,pack(values,MODE),compact_eligibility=True)):
        raise ValueError("packed numeric/polarity/budget state invalid")


@dataclass
class Shard:
    lo:int
    hi:int
    ids:torch.Tensor
    eligibility_pos:torch.Tensor
    local_exc:torch.Tensor
    arrival_key:torch.Tensor
    learner:DelayedThreeFactorSTDP
    native_count:int


def make_shards(learner,layout,budget):
    g=learner.graph
    n,d=g.n_pre,learner.max_delay
    midpoint=(n+1)//2
    ranges=[(0,midpoint)]+([(midpoint,n)] if midpoint<n else [])
    full_exc=layout.resolve_exc()
    exc_posts=g.post_indices.index_select(0,full_exc)
    shards=[]
    total=packed_elements(n,g.edge_count,layout.exc_count,d)
    for lo,hi in ranges:
        ids=((g.post_indices>=lo)&(g.post_indices<hi)).nonzero(as_tuple=True)[0]
        # Exact ordered edge subsequence with all incoming edges for each
        # assigned target; no split of a target's competitive reduction.
        ne=ids.numel()
        # Use global max delay as a conservative bound, actual may be lower.
        required=native_elements(n,ne,d)
        if required>MAX_PLASTICITY_ELEMENTS:
            raise ValueError("native reference shard exceeds element limit")
        total+=required
        if total>MAX_VALIDATION_ELEMENTS:
            raise ValueError("aggregate validation state exceeds planning limit")
        sg=SparseConnectivity(g.pre_indices.index_select(0,ids),g.post_indices.index_select(0,ids),
                              g.weights_nS.index_select(0,ids),g.is_inhibitory.index_select(0,ids),n,n)
        ds=tuple(learner.delays[i] for i in ids.cpu().tolist())
        ref=DelayedThreeFactorSTDP(sg,ds,learner.reward_parameters,excitatory_budget_nS=budget)
        if ref.max_delay!=d:
            raise ValueError("reference shard does not cover identical delay history domain")
        ep=((exc_posts>=lo)&(exc_posts<hi)).nonzero(as_tuple=True)[0]
        local_exc=(~sg.is_inhibitory).nonzero(as_tuple=True)[0]
        if ep.numel()!=local_exc.numel() or not torch.equal(ids.index_select(0,local_exc),full_exc.index_select(0,ep).to(ids.dtype)):
            raise AssertionError("shard excitatory mapping changed")
        arrival_key=(torch.tensor(ds,dtype=torch.int64,device=g.device)-1)*n+sg.pre_indices
        shards.append(Shard(lo,hi,ids,ep,local_exc,arrival_key,ref,required))
    if sum(s.ids.numel() for s in shards)!=g.edge_count or sum(s.eligibility_pos.numel() for s in shards)!=layout.exc_count:
        raise AssertionError("shard inventory incomplete")
    return shards,total


def extract_native(values,s):
    a,p,w,h,e=values
    weights=w.index_select(1,s.ids)
    local_e=torch.zeros_like(weights).index_copy(1,s.local_exc,e.index_select(1,s.eligibility_pos))
    return a.index_select(1,s.arrival_key),p,weights,h,local_e


def restore_shards(learner,layout,shards,native_states,step):
    # Reconstruct only a compact state, not a monolithic native checkpoint.
    values=make_packed_initial(learner,layout)
    a,p,w,h,e=values
    p=native_states[0][1].clone()
    h=native_states[0][3].clone()
    for s,raw in zip(shards,native_states,strict=True):
        s.learner.validate(pack(raw,MODE),1,step)
        ar,pr,wr,hr,er=raw
        if not exact(pr,p) or not exact(hr,h):
            raise ValueError("shard post/history disagreement")
        if not bool(torch.where(s.learner.graph.is_inhibitory,(er==0)&~torch.signbit(er),True).all()):
            raise ValueError("shard inhibited eligibility not positive zero")
        a.scatter_(1,s.arrival_key[None,:],ar)
        w.index_copy_(1,s.ids,wr)
        e.index_copy_(1,s.eligibility_pos,er.index_select(1,s.local_exc))
    result=(a,p,w,h,e)
    for s,raw in zip(shards,native_states,strict=True):
        if not all(exact(x,y) for x,y in zip(extract_native(result,s),raw,strict=True)):
            raise ValueError("shard native state not exactly factorable")
    validate_packed(learner,layout,result,step)
    return result


def check_shards(learner,layout,shards,initial,seq,dt,*,direct=False):
    candidate=packed_kernel(learner,MODE,dt,layout)
    current=initial
    refs=[unpack(s.learner.initial_state(1)) for s in shards]
    direct_state=None
    if direct:
        # Only for a native-bounded comparison: exercise the original guard.
        direct_state=unpack(learner.initial_state(1))
    maximum=0.
    signed=True
    restored=False
    for t,(spikes,slots,write,reward) in enumerate(seq):
        result=candidate(spikes,*current,slots,write,reward)
        if not all(bool(x) for x in result[6:10]):
            raise AssertionError("packed intermediate numerical validation failed")
        current=result[:5]
        validate_packed(learner,layout,current,t+1)
        native_actual=[]
        for i,s in enumerate(shards):
            expected=reference(s.learner,MODE,dt,spikes,refs[i],t,reward)
            actual=(*extract_native(current,s),result[5].index_select(1,s.ids),*result[6:9])
            c=comparison(expected,actual)
            if not c["passed"]:
                raise AssertionError(f"native shard {i} parity rejected at step {t}")
            maximum=max(maximum,c["max_abs_error"])
            signed=signed and all(exact(a,b) for a,b in zip(expected,actual,strict=True))
            refs[i]=expected[:5]
            s.learner.validate(pack(refs[i],MODE),1,t+1)
            s.learner.validate(pack(actual[:5],MODE),1,t+1)
            if t+1==len(seq)//2:
                native_actual.append(tuple(x.clone() for x in actual[:5]))
        if direct_state is not None:
            expected=reference(learner,MODE,dt,spikes,direct_state,t,reward)
            full=(*layout.expand(current),*result[5:9])
            c=comparison(expected,full)
            if not c["passed"]: raise AssertionError("monolithic direct reference mismatch")
            direct_state=expected[:5]
            learner.validate(pack(direct_state,MODE),1,t+1)
        if t+1==len(seq)//2:
            current=restore_shards(learner,layout,shards,native_actual,t+1)
            restored=True
        del result,native_actual
    if not restored:
        raise AssertionError("sharded tensor boundary not tested")
    changes=int((current[2]!=initial[2]).count_nonzero())
    return {"passed":True,"exact_signed_bits":signed,"max_abs_error":maximum,
            "sharded_native_tensor_roundtrip":"passed","direct_native_reference":"passed" if direct else "not_attempted_above_bound",
            "changed_batch_edges":changes}


def measure(learner,layout,initial,seq,dt,device,runs):
    fn=packed_kernel(learner,MODE,dt,layout)
    samples=[]
    for _ in range(runs):
        values=initial
        _sync(device);start=time.perf_counter()
        for t,(spikes,slots,write,reward) in enumerate(seq):
            result=fn(spikes,*values,slots,write,reward)
            if not bool(result[6]&result[7]&result[8]&result[9]):
                raise AssertionError("packed timed intermediate invalid")
            values=result[:5]
            validate_packed(learner,layout,values,t+1)
        _sync(device);samples.append(time.perf_counter()-start)
        del values,result
    median=statistics.median(samples)
    return {"median_seconds":median,"samples_seconds":samples,"isolated_steps_per_second":len(seq)/median}


@torch.no_grad()
def run(device,*,size=262144,runs=2):
    if type(size) is not int or not 16<=size<=MAX_NEURONS or type(runs) is not int or not 1<=runs<=3:
        raise ValueError("bounded scale outside allowed domain")
    if device.type not in ("cpu","mps") or (device.type=="mps" and not torch.backends.mps.is_available()):
        raise RuntimeError("requested device unavailable; no fallback")
    report={"benchmark_kind":"sharded_packed_learning_scale_v1","environment":_metadata(device),
            "neurons":size,"edges":size*16,"native_element_limit":MAX_PLASTICITY_ELEMENTS,
            "validation_element_limit":MAX_VALIDATION_ELEMENTS,"preflight":preflight(size,device),"rows":[],
            "limitations":["Isolated learning with externally generated emitted spikes, not recurrent circuit or biological performance.",
                "Disjoint target-native reference shards preserve all incoming competitive reductions, original native guards intact.",
                "No monolithic native state above its cap; packed guard applies to actual representation.",
                "Sharded tensor roundtrip only; no new production serialized checkpoint or native cap change.",
                "Timing state-resident packed kernel with full validity checks, excludes reference and shard restoration; no allocator memory claim."]}
    if report["preflight"]["status"]!="ready":
        report["status"]=report["preflight"]["status"]
        return report
    base,_,reward,budget=learning_workload(size,STEPS,device)
    cfg,_=condition(base,reward,budget,"competitive")
    learner=cfg.learner()
    g,d=learner.graph,learner.max_delay
    exc=int((~g.is_inhibitory).sum())
    required=packed_elements(size,g.edge_count,exc,d)
    native=native_elements(size,g.edge_count,d)
    report.update(excitatory_edges=exc,packed_required_elements=required,monolithic_native_required_elements=native,
                  monolithic_native_allowed=native<=MAX_PLASTICITY_ELEMENTS)
    if required>MAX_PLASTICITY_ELEMENTS:
        report["status"]="packed_element_limit"
        return report
    layout=RelativePackedLayout(learner)
    initial=make_packed_initial(learner,layout)
    assert sum(x.numel() for x in initial)==required
    report["packed_state_tensor_bytes"]=sum(x.numel()*x.element_size() for x in initial)
    report["extra_static_index_bytes"]=layout.relative.bytes()+layout.delay_ids.numel()*layout.delay_ids.element_size()
    report["decoded_index_temporary_bytes"]=4*exc
    shards,total=make_shards(learner,layout,budget)
    report["validation_state_elements_planned"]=total
    report["reference_shards"]=[{"target_start":s.lo,"target_end_exclusive":s.hi,"edges":s.ids.numel(),"native_elements":s.native_count} for s in shards]
    # All parity checks complete before timing. Do not retain any reference
    # shard graph/state during the timed packed-only run.
    checked=[]
    for period in (256,8):
        seq=tuple(inputs(learner,MODE,period))
        check=check_shards(learner,layout,shards,initial,seq,cfg.dt_ms,direct=native<=MAX_PLASTICITY_ELEMENTS)
        checked.append((period,check))
        del seq
    del shards
    gc.collect()
    _sync(device)
    if device.type=="mps": torch.mps.empty_cache()
    for period,check in checked:
        seq=tuple(inputs(learner,MODE,period))
        t=measure(learner,layout,initial,seq,cfg.dt_ms,device,runs)
        report["rows"].append({"period":period,"steps":STEPS,"parity":check,"timing":t})
    report["status"]="measured"
    return report


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--device",choices=("cpu","mps"),required=True)
    p.add_argument("--size",type=int,required=True)
    p.add_argument("--runs",type=int,default=2)
    p.add_argument("--output",type=Path,required=True)
    a=p.parse_args()
    torch.set_num_threads(2)
    r=run(torch.device(a.device),size=a.size,runs=a.runs)
    a.output.parent.mkdir(parents=True,exist_ok=True)
    out=json.dumps(r,indent=2,allow_nan=False)
    a.output.write_text(out+"\n",encoding="utf-8")
    print(out)


if __name__=="__main__":
    main()
