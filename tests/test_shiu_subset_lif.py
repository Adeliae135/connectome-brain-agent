import hashlib,json
from pathlib import Path
import numpy as np
from data.empirical.flywire.shiu_subset_lif import run

def test_exact_small_voltage_lif_and_ablations():
    # synthetic directed two-node graph with known signed count, not biological
    rows=[[0,1,400,1,400]]
    s=run(2,rows,[(0,0)],steps=160)
    d=run(2,rows,[(0,0)],steps=160,dense=True)
    assert all(np.array_equal(a,b) for a,b in zip(s,d,strict=True))
    assert s[0][0,0] and s[0][:18,1].sum()==0
    assert s[0][18:,1].any()
    ab=run(2,rows,[(0,0)],steps=160,disable_recurrence=True)
    assert ab[0][:,1].sum()==0
    assert not run(2,rows,[],steps=160)[0].any()
    inh=run(2,[[0,1,400,-1,-400]],[(0,0)],steps=160)
    assert not inh[0][:,1].any()

def test_pinned_actual_33_node_aggregate():
    p=Path(__file__).resolve().parents[1]/"data/empirical/flywire/shiu_v783_lif_summary.json"
    raw=p.read_bytes();assert hashlib.sha256(raw).hexdigest()=="9762874db53b8043fb4033beedf123ff06f1714756b3347bfe453319af20ecca"
    d=json.loads(raw)
    assert d["neurons"]==33 and d["directed_pairs"]==190 and d["steps"]==4000
    assert d["subset_sha256"]=="5f4700a8de1e00d9d715178709dc40986411e765f48c2fa4b839cbe5774e84b9"
    for case in d["cases"].values():
        assert case["exact_sparse_dense"] and case["no_stimulation"]["spikes"]==case["no_recurrence"]["other_neuron_spikes"]==0
    assert d["cases"]["all_positive_sources"]["stimulated"]["other_neuron_spikes"]==80
    assert d["cases"]["highest_induced_degree"]["stimulated"]["other_neuron_spikes"]==0
    assert d["cases"]["highest_positive_multiplicity"]["stimulated"]["other_neuron_spikes"]==0
