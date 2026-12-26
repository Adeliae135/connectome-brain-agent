"""Train/validation/test timing-aware context on pinned FlyWire subset.

Experimental observer only. Count distributions back off from precise
past firing quarters to coarse history and train-only priors. Candidate and
confidence threshold selected on validation episodes, never test.
"""
from __future__ import annotations
import argparse,json,itertools
from collections import Counter,defaultdict
from pathlib import Path
import numpy as np
from data.empirical.flywire.shiu_subset_lif import load_actual,run,SUBSET_SHA
from evaluation.flywire_context import stimuli,observe_patterns,BIN_STEPS
from evaluation.flywire_episode_transfer import MOTIFS,summarize,baseline,memory_predict

ORDERS=tuple(itertools.permutations(range(3)))
SPLITS=(("train",ORDERS[:3],5,12731,0,16),
        ("validation",ORDERS[3:4],6,19331,16,26),
        ("test",ORDERS[4:],6,24971,26,41))
BINS=4
ALPHAS=(2.,8.,32.)
THRESHOLDS=(.6,.7,.8,.9)
def protocol():
    out={}
    for name,orders,reps,seed,lo,hi in SPLITS:
        rng=np.random.default_rng(seed)
        out[name]=[(tuple(x for i in order for x in MOTIFS[i]),tuple(map(int,rng.integers(lo,hi,size=12))))
                   for order in orders for _ in range(reps)]
    return out

def timing_patterns(spikes,readout):
    # Compress past quarter-bin spike presence, no stimulus phase is passed.
    b=spikes[:,readout].reshape(-1,BINS,BIN_STEPS//BINS,len(readout)).any(axis=2)
    return [tuple(np.flatnonzero(x.reshape(-1)).tolist()) for x in b]

def simulate(s):
    n=s["node_count"];rows=s["model_rows"];groups,readout=stimuli(n,rows)
    splits={}
    for name,eps in protocol().items():
        result=[]
        for schedule,jitters in eps:
            pulses=[(t*BIN_STEPS+j,i) for t,(g,j) in enumerate(zip(schedule,jitters,strict=True)) for i in groups[g]]
            a=run(n,rows,pulses,steps=len(schedule)*BIN_STEPS)
            b=run(n,rows,pulses,steps=len(schedule)*BIN_STEPS,dense=True)
            if not all(np.array_equal(x,y) for x,y in zip(a,b,strict=True)):raise ValueError("dense/sparse mismatch")
            result.append(dict(schedule=schedule,patterns=observe_patterns(a[0],readout),
                timing=timing_patterns(a[0],readout),undriven_spikes=int(a[0][:,readout].sum())))
        splits[name]=result
    return splits,len(readout)

def keys(ep,t):
    p=ep["patterns"]; z=ep["timing"]
    return (("one",p[t-1]),("two",p[t-2],p[t-1]),("timed",z[t-2],z[t-1]))

def fit(train):
    cnt=defaultdict(Counter);prior=Counter()
    for ep in train:
        for t in range(2,len(ep["patterns"])):
            p=ep["patterns"][t];prior[p]+=1
            for k in keys(ep,t):cnt[k][p]+=1
    if not prior:raise ValueError("empty training")
    # Freeze dictionary contents as ordinary values; no defaultdict access on prediction.
    return dict(prior),{k:dict(v) for k,v in cnt.items()}

def distribution(state,ep,t,alpha,timed):
    prior,cnt=state;den=sum(prior.values());d={p:n/den for p,n in prior.items()}
    ks=keys(ep,t)
    for k in ks if timed else ks[:2]:
        counts=cnt.get(k,{})
        total=sum(counts.values())
        if total:
            d={p:(counts.get(p,0)+alpha*prob)/(total+alpha) for p,prob in d.items()}
    return d

def evaluate(state,episodes,alpha,timed,threshold):
    preds=[];loss=0.;N=0
    for ep in episodes:
        rows=[]
        for t,p in enumerate(ep["patterns"]):
            if t<2:continue
            d=distribution(state,ep,t,alpha,timed)
            top=min(d,key=lambda k:(-d[k],k))
            rows.append((p,top,threshold is not None and d[top]>=threshold))
            loss+=sum((q-float(k==p))**2 for k,q in d.items())+(0 if p in d else 1.)
            N+=1
        preds.append(rows)
    return {**summarize(preds),"brier":loss/N}

def select(state,validation):
    rows=[]
    for timed in (False,True):
        for alpha in ALPHAS:
            row=evaluate(state,validation,alpha,timed,None)
            rows.append((row["brier"],timed,alpha,row))
    best=min(rows,key=lambda x:x[:3])
    _,timed,alpha,_=best;threshold=None
    for th in THRESHOLDS:
        r=evaluate(state,validation,alpha,timed,th)
        if r["accepted"]>=.2*r["scored_bins"] and r["accepted_correct"]>=.8*r["accepted"]:
            threshold=th;break
    return dict(timed=timed,alpha=alpha,threshold=threshold,
      validation_candidates=[dict(timed=t,alpha=a,brier=b,correct=r["correct"]) for b,t,a,r in rows])

def benchmark(s):
    splits,readout=simulate(s);tr,va,te=(splits[k] for k in ("train","validation","test"))
    state=fit(tr); before=repr(state);selection=select(state,va)
    alpha=selection["alpha"];timed=selection["timed"];th=selection["threshold"]
    chosen=evaluate(state,te,alpha,timed,th)
    # Timing-only candidate vs matched-coarse at same shrinkage, reported even if selection rejects it.
    matched_coarse=evaluate(state,te,alpha,False,th)
    matched_timed=evaluate(state,te,alpha,True,th)
    if repr(state)!=before:raise ValueError("state changed")
    return dict(kind="flywire_timing_transfer_v1",subset_sha256=SUBSET_SHA,readout_neurons=readout,
        train_episodes=len(tr),validation_episodes=len(va),test_episodes=len(te),
        test_undriven_spikes=sum(e["undriven_spikes"] for e in te),dense_sparse_exact=True,
        split_orders={n:[list(x) for x in orders] for n,orders,*_ in SPLITS},
        jitter_bounds={n:[lo,hi-1] for n,_,_,_,lo,hi in SPLITS},
        selection=selection,frozen_exact=True,
        test=dict(selected=chosen,matched_coarse=matched_coarse,matched_timed=matched_timed,
           exact_depth2=memory_predict(tr,te,readout+1,2),
           shuffled_depth2=memory_predict(tr,te,readout+1,2,shuffle=True),
           phase=baseline(tr,te,lambda ep,t:t),
           stimulus_oracle=baseline(tr,te,lambda ep,t:ep["schedule"][t])))
def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--audit",type=Path,required=True);p.add_argument("--output",type=Path,required=True);a=p.parse_args()
    if a.output.exists():raise FileExistsError("refuse overwrite")
    with a.output.open("x") as f:json.dump(benchmark(load_actual(a.audit)),f,sort_keys=True,indent=2);f.write("\n")
if __name__=="__main__":main()
