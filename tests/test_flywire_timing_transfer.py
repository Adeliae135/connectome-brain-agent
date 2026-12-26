import json,hashlib
from pathlib import Path
import numpy as np
from evaluation.flywire_timing_transfer import protocol,timing_patterns,fit,distribution,select,evaluate

def test_split_and_phase_encoding():
    p=protocol();s={k:{x for x,_ in v} for k,v in p.items()}
    assert not s["train"]&s["validation"] and not s["train"]&s["test"] and not s["validation"]&s["test"]
    assert [len(p[k]) for k in ("train","validation","test")]==[15,6,12]
    f=np.zeros((200,2),bool);f[25,1]=True
    assert timing_patterns(f,[1])==[(1,),()]

def test_frozen_count_distribution():
    ep=dict(patterns=[(0,),(1,),(2,),(1,)]*3,timing=[(0,),(1,),(2,),(3,)]*3)
    state=fit([ep]*4);before=repr(state)
    d=distribution(state,ep,2,8.,True)
    assert abs(sum(d.values())-1)<1e-12
    chosen=select(state,[ep]*2)
    r=evaluate(state,[ep]*2,chosen["alpha"],chosen["timed"],chosen["threshold"])
    assert r["scored_bins"]==20 and r["correct"]==20
    assert repr(state)==before

def test_pinned_actual_result():
    p=Path(__file__).resolve().parents[1]/"data/empirical/flywire/shiu_v783_timing_summary.json"
    raw=p.read_bytes()
    assert hashlib.sha256(raw).hexdigest()=="ce3fa0a6e91eee4ac1238ce38ea4b50a999c61fbb648202b2a4b2fbcb253443c"
    d=json.loads(raw);r=d["test"];s=d["selection"]
    assert d["dense_sparse_exact"] and d["frozen_exact"]
    assert (d["train_episodes"],d["validation_episodes"],d["test_episodes"])==(15,6,12)
    assert (s["timed"],s["alpha"],s["threshold"])==(True,8.0,.6)
    assert (r["selected"]["correct"],r["selected"]["scored_bins"])==(39,120)
    assert r["matched_coarse"]["correct"]==30 and r["exact_depth2"]["correct"]==27
    assert r["selected"]["accepted_correct"]==3 and r["selected"]["accepted"]==6
    assert r["selected"]["brier"]<r["matched_coarse"]["brier"]
