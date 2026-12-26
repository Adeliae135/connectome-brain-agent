"""Research-only context prediction from pinned source-model LIF output.

No root identifiers, edge rows, or per-neuron traces are written by this
module's summary. The observer never changes circuit dynamics or weights.
Task: predict the next bin of *undriven* neuron activity, not stimulus class.
"""
from __future__ import annotations
import argparse,json,hashlib
from pathlib import Path
import numpy as np
from data.empirical.flywire.shiu_subset_lif import load_actual,run,SUBSET_SHA
from core.memory.context_sequence_memory import ContextSequenceMemory,ContextSequenceConfig

BIN_STEPS=100
TRAIN_REPEATS=10
TEST_REPEATS=10
# Same A occurs after different context; all cases fixed from topology, not output.
SCHEDULE=(1,0,2,4,3,0,4,4)

def stimuli(n,rows):
    positive=sorted({r[0] for r in rows if r[3]==1})
    readout=sorted(set(range(n))-set(positive))
    if len(positive)<2 or len(readout)<2:
        raise ValueError("insufficient structural strata")
    # A all positive; B/C/D the sources of the first/second/third undriven
    # target, sorted by local index. If only two targets, use disjoint parity.
    groups=[positive]
    for target in readout[:3]:
        groups.append(sorted({i for i,j,_,sign,_ in rows if j==target and sign==1}))
    if len(groups)<4:groups.append(positive[::2])
    if any(not g for g in groups):raise ValueError("empty structural group")
    return groups+[[]],readout

def observe_patterns(spikes,readout):
    bits=spikes[:,readout].reshape(-1,BIN_STEPS,len(readout)).any(axis=1)
    return [tuple(np.flatnonzero(p).tolist()) or (len(readout),) for p in bits]

def score(patterns,features,train_n,depth):
    if not 2<=train_n<len(patterns):raise ValueError("invalid split")
    m=ContextSequenceMemory(ContextSequenceConfig(features=features,max_active=features,
        context_length=depth,max_transitions=4096,min_support=2,min_confidence=.6))
    s=m.initial_state()
    for i,p in enumerate(patterns[:train_n]):s,_=m.observe(p,s,step_index=i,learn=True)
    frozen=s.rows; hits=accepted=correct=unknown=0
    brier=0.
    for i,p in enumerate(patterns[train_n:],train_n):
        s,o=m.observe(p,s,step_index=i,learn=False)
        pred=o.prediction; d=dict(pred.outcomes)
        top=pred.outcomes[0][0] if pred.outcomes else None
        hits+=top==p;unknown+=top is None
        accepted+=pred.accepted; correct+=pred.accepted and top==p
        brier+=sum((prob-float(k==p))**2 for k,prob in d.items())+(0 if p in d else 1)
    assert s.rows==frozen
    count=len(patterns)-train_n
    return dict(test_bins=count,forced_correct=hits,accepted=accepted,accepted_correct=correct,
                unknown=unknown,mean_brier=brier/count,learned_transitions=len(frozen),frozen_exact=True)

def benchmark(s):
    n=s["node_count"];rows=s["model_rows"]
    groups,readout=stimuli(n,rows)
    ids=SCHEDULE*(TRAIN_REPEATS+TEST_REPEATS);train_n=len(SCHEDULE)*TRAIN_REPEATS
    pulses=[(t*BIN_STEPS,i) for t,g in enumerate(ids) for i in groups[g]]
    steps=len(ids)*BIN_STEPS
    results={}
    for mode in ("source_graph","no_recurrence","no_stimulation"):
        args=pulses if mode!="no_stimulation" else []
        sparse=run(n,rows,args,steps=steps,disable_recurrence=mode=="no_recurrence")
        dense=run(n,rows,args,steps=steps,dense=True,disable_recurrence=mode=="no_recurrence")
        assert all(np.array_equal(a,b) for a,b in zip(sparse,dense,strict=True))
        patterns=observe_patterns(sparse[0],readout)
        test=patterns[train_n:]; silent=(len(readout),)
        # Baseline only uses training frequencies, tie broken deterministically.
        from collections import Counter
        most=min(Counter(patterns[:train_n]),key=lambda p:(-Counter(patterns[:train_n])[p],p))
        results[mode]=dict(total_spikes=int(sparse[0].sum()),undriven_spikes=int(sparse[0][:,readout].sum()),
            train_distinct=len(set(patterns[:train_n])),test_distinct=len(set(test)),
            test_silent=sum(p==silent for p in test),test_bins=len(test),
            majority_correct=sum(p==most for p in test),
            pattern_frequency=sorted(Counter(test).values(),reverse=True),
            depth1=score(patterns,len(readout)+1,train_n,1),depth2=score(patterns,len(readout)+1,train_n,2),
            dense_sparse_exact=True)
    return dict(kind="flywire_context_undriven_v1",subset_sha256=SUBSET_SHA,
        neurons=n,directed_pairs=len(rows),readout_neurons=len(readout),stimulus_group_sizes=list(map(len,groups)),
        sequence=list(SCHEDULE),bin_steps=BIN_STEPS,train_bins=train_n,test_bins=len(ids)-train_n,
        pulse_count=len(pulses),results=results)
def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--audit",type=Path,required=True);p.add_argument("--output",type=Path,required=True);a=p.parse_args()
    if a.output.exists():raise FileExistsError("refuse overwrite")
    a.output.write_text(json.dumps(benchmark(load_actual(a.audit)),sort_keys=True,indent=2)+"\n")
if __name__=="__main__":main()
