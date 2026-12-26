"""Pinned #503 proof, recompute scores on actual observed spike patterns."""
import json,hashlib
from pathlib import Path
from core.context_sequence_memory import ContextSequenceMemory,ContextSequenceConfig
def test_pinned_non_saturated_report():
    raw=(Path(__file__).resolve().parents[1]/"evaluation/results/contextual_spike_discrimination_qc.json").read_bytes()
    assert hashlib.sha256(raw).hexdigest()=="50c70f7e8593d9f92a3468eab52cc1214d2c111997f15ce70dd765a47b9e2222"
    d=json.loads(raw);assert d["informative_trace"] and d["same_spike_trace"]
    patterns=[tuple(p) for p in d["observed_patterns"]];assert len(patterns)==160
    for depth in (1,2):
        m=ContextSequenceMemory(ContextSequenceConfig(9,depth,8,4096,2,.6))
        s=m.initial_state();hits=accepted=correct=0
        for t,p in enumerate(patterns):
            s,o=m.observe(p,s,step_index=t,learn=t<80)
            if t==79:rows=s.rows
            if t>=80:
                h=bool(o.prediction.outcomes) and o.prediction.outcomes[0][0]==p
                hits+=h;accepted+=o.prediction.accepted;correct+=h and o.prediction.accepted
        assert s.rows==rows
        assert (hits,accepted,correct)==((60,40,40) if depth==1 else (80,80,80))
