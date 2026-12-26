"""Bounded synthetic shared-cue sequence discrimination with frozen evaluation."""
from __future__ import annotations
import argparse,hashlib,json,random
from pathlib import Path
from core.memory.context_sequence_memory import ContextSequenceConfig,ContextSequenceMemory

def run(contexts=16,train_repeats=4,test_repeats=8,seed=102):
    if type(contexts) is not int or not 2<=contexts<=64 or not 2<=train_repeats<=16 or not 1<=test_repeats<=16:
        raise ValueError("benchmark bounds")
    cues=[(2*i,2*i+1) for i in range(contexts)]
    shared=(2*contexts,2*contexts+1)
    outcomes=[(2*contexts+2+2*i,2*contexts+3+2*i) for i in range(contexts)]
    train=list(range(contexts))*train_repeats;random.Random(seed).shuffle(train)
    test=list(range(contexts))*test_repeats;random.Random(seed+1).shuffle(test)
    result={"kind":"context_sequence_memory_v1","contexts":contexts,"train_episodes":len(train),"test_episodes":len(test),"seed":seed,"rows":{}}
    for depth in (1,2):
        m=ContextSequenceMemory(ContextSequenceConfig(features=4*contexts+2,context_length=depth,max_active=2,min_support=2,min_confidence=.6))
        s=m.initial_state()
        for i in train:
            s=m.begin_episode(s)
            for p in (cues[i],shared,outcomes[i]):
                s,_=m.observe(p,s,step_index=s.step+1)
        # Freeze the learned transitions before all evaluation.
        initial=s.rows
        hits=accepted=accepted_hits=0;probability_loss=0.
        for i in test:
            s=m.begin_episode(s)
            for p in (cues[i],shared,outcomes[i]):
                s,o=m.observe(p,s,step_index=s.step+1,learn=False)
            pred=o.prediction
            assert pred.outcomes
            hit=pred.outcomes[0][0]==outcomes[i]
            hits+=hit;accepted+=pred.accepted;accepted_hits+=pred.accepted and hit
            probs=dict(pred.outcomes)
            probability_loss+=sum((probs.get(q,0.)-float(q==outcomes[i]))**2 for q in outcomes)
        assert s.rows==initial
        raw=json.dumps(m.to_sections(s),sort_keys=True,separators=(",",":")).encode()
        assert m.from_sections(json.loads(raw))==s
        n=len(test)
        result["rows"][str(depth)]={"forced_top1_accuracy":hits/n,"coverage":accepted/n,
            "accepted_correct_fraction":accepted_hits/n,"accepted_accuracy":accepted_hits/accepted if accepted else None,
            "multiclass_brier":probability_loss/n,"transitions":len(s.rows),"state_sha256":hashlib.sha256(raw).hexdigest()}
    return result

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--output",type=Path,required=True)
    a=p.parse_args()
    if a.output.exists():raise FileExistsError("refuse overwrite")
    a.output.parent.mkdir(parents=True,exist_ok=True)
    a.output.write_text(json.dumps(run(),indent=2,sort_keys=True)+"\n")
if __name__=="__main__":main()
