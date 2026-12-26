import json
from pathlib import Path
import numpy as np
from evaluation.flywire_context import benchmark,observe_patterns,score,BIN_STEPS

def test_context_is_frozen_and_beats_last_symbol_on_known_sequence():
    pats=[(0,),(1,),(2,),(1,)]*20
    shallow=score(pats,3,40,1); deep=score(pats,3,40,2)
    assert shallow["forced_correct"]==30
    assert deep["forced_correct"]==40
    assert deep["accepted_correct"]==40 and deep["frozen_exact"]

def test_bin_only_undriven_and_explicit_silence():
    f=np.zeros((2*BIN_STEPS,3),dtype=bool)
    f[0,0]=True
    f[BIN_STEPS+5,1]=True
    assert observe_patterns(f,[1,2])==[(2,),(0,)]

def test_recurrence_ablation_and_sparse_dense():
    rows=[[0,2,400,1,400],[0,3,400,1,400],[1,4,400,1,400]]
    r=benchmark(dict(node_count=5,model_rows=rows))
    a=r["results"]
    assert all(x["dense_sparse_exact"] for x in a.values())
    assert a["source_graph"]["undriven_spikes"]>0
    assert a["no_recurrence"]["undriven_spikes"]==a["no_stimulation"]["total_spikes"]==0
    assert all(x["depth2"]["frozen_exact"] for x in a.values())

def test_actual_pinned_summary():
    repo=Path(__file__).resolve().parents[1]
    p=repo/"data/empirical/flywire/shiu_v783_context_summary.json"
    r=json.loads(p.read_text()); a=r["results"]
    assert r["neurons"]==33 and r["directed_pairs"]==190 and r["readout_neurons"]==3
    assert r["subset_sha256"]=="5f4700a8de1e00d9d715178709dc40986411e765f48c2fa4b839cbe5774e84b9"
    assert r["train_bins"]==r["test_bins"]==80
    assert a["source_graph"]["undriven_spikes"]==180
    assert a["source_graph"]["test_distinct"]==3
    assert a["source_graph"]["majority_correct"]==40
    assert a["source_graph"]["depth1"]["forced_correct"]==50
    assert a["source_graph"]["depth2"]["forced_correct"]==70
    assert a["source_graph"]["depth2"]["accepted_correct"]==60
    assert a["no_recurrence"]["undriven_spikes"]==a["no_stimulation"]["total_spikes"]==0
    assert all(x["dense_sparse_exact"] and x["depth1"]["frozen_exact"] and x["depth2"]["frozen_exact"] for x in a.values())
