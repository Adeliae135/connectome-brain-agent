"""Held-out episode transfer in a source-derived engineering circuit.

Stimulus orders and non-overlapping pulse jitters predeclared; memory observes
past undriven output only. A stimulus oracle is a separate, stronger baseline.
"""
from __future__ import annotations
import argparse,itertools,json
from collections import Counter,defaultdict
from pathlib import Path
import numpy as np
from data.empirical.flywire.shiu_subset_lif import load_actual,run,SUBSET_SHA
from core.memory.context_sequence_memory import ContextSequenceMemory,ContextSequenceConfig
from evaluation.flywire_context import stimuli,observe_patterns,BIN_STEPS

MOTIFS=((2,0,3,4),(3,0,2,4),(4,0,3,4))
ORDERS=tuple(itertools.permutations(range(3)))
TRAIN_ORDERS=ORDERS[:4]
TEST_ORDERS=ORDERS[4:]
N_TRAIN_REPEATS=4
N_TEST_REPEATS=6
COMMON_START=2

def protocol():
    result={}
    for split,orders,reps,seed,lo,hi in (
        ("train",TRAIN_ORDERS,N_TRAIN_REPEATS,8713,0,11),
        ("test",TEST_ORDERS,N_TEST_REPEATS,9271,12,26),
    ):
        rng=np.random.default_rng(seed)
        result[split]=[(tuple(x for i in order for x in MOTIFS[i]),
          tuple(int(x) for x in rng.integers(lo,hi,size=12))) for order in orders for _ in range(reps)]
    return result

def simulate(s):
    n=s["node_count"];rows=s["model_rows"]
    groups,readout=stimuli(n,rows)
    out={}
    for mode in ("source_graph","no_recurrence"):
        by_split={}
        for split,episodes in protocol().items():
            result=[]
            for schedule,jitters in episodes:
                pulses=[(t*BIN_STEPS+offset,i) for t,(g,offset) in enumerate(zip(schedule,jitters,strict=True)) for i in groups[g]]
                kwargs=dict(steps=len(schedule)*BIN_STEPS,disable_recurrence=mode=="no_recurrence")
                a=run(n,rows,pulses,**kwargs);b=run(n,rows,pulses,dense=True,**kwargs)
                if not all(np.array_equal(x,y) for x,y in zip(a,b,strict=True)):raise ValueError("sparse/dense mismatch")
                result.append(dict(schedule=schedule,patterns=observe_patterns(a[0],readout),undriven_spikes=int(a[0][:,readout].sum())))
            by_split[split]=result
        out[mode]=by_split
    return out,len(readout)

def summarize(predictions):
    # Each row is (actual, predicted or None, accepted). Aggregate exact counts
    # and mean per-class recall. Unknown predictions count as wrong.
    counts=Counter();hits=Counter();n=accepted=accepted_right=correct=0
    per_episode=[]
    for episode in predictions:
        right=0
        for p,q,accept in episode:
            good=p==q; counts[p]+=1;hits[p]+=good;n+=1;right+=good;correct+=good
            accepted+=accept;accepted_right+=accept and good
        per_episode.append([right,len(episode)])
    if not n:raise ValueError("empty prediction evaluation")
    return dict(scored_bins=n,correct=correct,accepted=accepted,accepted_correct=accepted_right,
      balanced_accuracy=sum(hits[p]/count for p,count in counts.items())/len(counts),
      distinct_targets=len(counts),per_episode_correct=per_episode)

def memory_predict(train,test,features,depth,*,shuffle=False):
    m=ContextSequenceMemory(ContextSequenceConfig(features=features,context_length=depth,
        max_active=features,max_transitions=4096,min_support=2,min_confidence=.6))
    state=m.initial_state(); rng=np.random.default_rng(823)
    for ep in train:
        state=m.begin_episode(state)
        seq=ep["patterns"][:]
        if shuffle:seq=[seq[int(i)] for i in rng.permutation(len(seq))]
        for p in seq:state,_=m.observe(p,state,step_index=state.step+1,learn=True)
    frozen=state.rows;predictions=[]
    for ep in test:
        state=m.begin_episode(state);out=[]
        for t,p in enumerate(ep["patterns"]):
            state,o=m.observe(p,state,step_index=state.step+1,learn=False)
            if t>=COMMON_START:
                pr=o.prediction
                out.append((p,pr.outcomes[0][0] if pr.outcomes else None,pr.accepted))
        predictions.append(out)
    if state.rows!=frozen:raise ValueError("test updated the memory")
    return {**summarize(predictions),"learned_transitions":len(frozen),"frozen_exact":True}

def baseline(train,test,key):
    table=defaultdict(Counter)
    for ep in train:
        for t,p in enumerate(ep["patterns"]):
            if t>=COMMON_START:table[key(ep,t)][p]+=1
    result=[]
    for ep in test:
        out=[]
        for t,p in enumerate(ep["patterns"]):
            if t<COMMON_START:continue
            counts=table.get(key(ep,t),{})
            q=min(counts,key=lambda p:(-counts[p],p)) if counts else None
            accepted=bool(counts) and sum(counts.values())>=2 and counts[q]/sum(counts.values())>=.6
            out.append((p,q,accepted))
        result.append(out)
    return summarize(result)

def benchmark(s):
    simulations,readout=simulate(s);results={}
    for mode,splits in simulations.items():
        tr,te=splits["train"],splits["test"]
        results[mode]=dict(train_episodes=len(tr),test_episodes=len(te),
            test_undriven_spikes=sum(x["undriven_spikes"] for x in te),
            train_undriven_spikes=sum(x["undriven_spikes"] for x in tr),
            dense_sparse_exact=True,
            majority=baseline(tr,te,lambda ep,t:0),
            phase=baseline(tr,te,lambda ep,t:t),
            stimulus_oracle=baseline(tr,te,lambda ep,t:ep["schedule"][t]),
            depth1=memory_predict(tr,te,readout+1,1),
            depth2=memory_predict(tr,te,readout+1,2),
            shuffled_depth2=memory_predict(tr,te,readout+1,2,shuffle=True))
    return dict(kind="flywire_episode_transfer_v1",subset_sha256=SUBSET_SHA,readout_neurons=readout,
        motifs=MOTIFS,train_orders=TRAIN_ORDERS,test_orders=TEST_ORDERS,
        train_jitter_steps=[0,10],test_jitter_steps=[12,25],bins_per_episode=12,
        scored_start_bin=COMMON_START,results=results)
def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--audit",type=Path,required=True);p.add_argument("--output",type=Path,required=True);a=p.parse_args()
    if a.output.exists():raise FileExistsError("refuse overwrite")
    with a.output.open("x") as f:json.dump(benchmark(load_actual(a.audit)),f,sort_keys=True,indent=2);f.write("\n")
if __name__=="__main__":main()
