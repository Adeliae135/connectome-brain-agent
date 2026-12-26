import json,hashlib
from pathlib import Path
from evaluation.flywire_episode_transfer import protocol,memory_predict,baseline,summarize

def test_complete_episode_holdout_and_jitter_disjoint():
    p=protocol()
    tr,te=p["train"],p["test"]
    assert len(tr)==16 and len(te)==12
    assert not {s for s,_ in tr}&{s for s,_ in te}
    assert all(0<=j<=10 for _,js in tr for j in js)
    assert all(12<=j<=25 for _,js in te for j in js)

def test_frozen_context_and_balanced_metrics():
    tr=[dict(schedule=(0,1,2,1)*3,patterns=[(0,),(1,),(2,),(1,)]*3)]*4
    te=[dict(schedule=(2,1,0,1)*3,patterns=[(2,),(1,),(0,),(1,)]*3)]*2
    r=memory_predict(tr,te,3,2)
    assert r["frozen_exact"] and r["scored_bins"]==20
    assert r["correct"]==20 and r["balanced_accuracy"]==1
    b=baseline(tr,te,lambda ep,t:ep["schedule"][t])
    assert b["correct"]==20
    o=summarize([[((0,),None,False),((1,),(1,),True)]])
    assert o["balanced_accuracy"]==.5 and o["accepted_correct"]==1

def test_pinned_actual_episode_transfer_result():
    p=Path(__file__).resolve().parents[1]/"data/empirical/flywire/shiu_v783_episode_summary.json"
    raw=p.read_bytes()
    assert hashlib.sha256(raw).hexdigest()=="f506a36aed5f0beb3af9bf4090b34eb742aef6c0b99b85fca55050c00912f5ff"
    d=json.loads(raw);a=d["results"]["source_graph"];b=d["results"]["no_recurrence"]
    assert a["train_episodes"]==16 and a["test_episodes"]==12
    assert a["test_undriven_spikes"]==147 and b["test_undriven_spikes"]==0
    assert a["depth2"]["correct"]==63 and a["depth2"]["scored_bins"]==120
    assert a["depth2"]["accepted"]==72 and a["depth2"]["accepted_correct"]==36
    assert a["shuffled_depth2"]["correct"]==60 and a["shuffled_depth2"]["accepted"]==0
    assert a["shuffled_depth2"]["balanced_accuracy"]>a["depth2"]["balanced_accuracy"]
    assert all(row["dense_sparse_exact"] and row["depth1"]["frozen_exact"] and row["depth2"]["frozen_exact"] for row in (a,b))
