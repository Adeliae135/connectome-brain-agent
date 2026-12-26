import json,hashlib
from pathlib import Path
import numpy as np
import pytest
from data.empirical.flywire.shiu_subset_lif import run,validate_graph

def test_bounded_expanded_reference_and_ablation():
    n=257
    rows=[[0,256,400,1,400]]
    pulses=[(0,0)]
    a=run(n,rows,pulses,steps=100)
    b=run(n,rows,pulses,steps=100,dense=True)
    assert all(np.array_equal(x,y) for x,y in zip(a,b))
    assert a[0][:,256].sum()>0
    assert run(n,rows,pulses,steps=100,disable_recurrence=True)[0][:,256].sum()==0
    with pytest.raises(ValueError):validate_graph(258,[])
    with pytest.raises(ValueError):run(257,[],[],steps=100000)

def test_scale_evidence_is_exact_and_bounded():
    p=Path(__file__).resolve().parents[1]/"data/empirical/flywire/shiu_v783_scale_summary.json"
    raw=p.read_bytes()
    assert hashlib.sha256(raw).hexdigest()=="937c54b77074a959914411e88456c33bd374782ea066452fc44068bd29239862"
    d=json.loads(raw); r=d["results"]
    assert r["33"]["subset_sha256"]=="5f4700a8de1e00d9d715178709dc40986411e765f48c2fa4b839cbe5774e84b9"
    assert d["full_graph_neurons"]==138639
    assert set(r)=={"33","129","257"}
    for n,edges,multiplicity,other in [(33,190,2963,80),(129,819,8746,81),(257,1940,16635,100)]:
        row=r[str(n)]
        sim=row["simulation"]; case=sim["cases"]["all_positive_sources"]
        assert sim["neurons"]==n and sim["directed_pairs"]==edges
        assert row["synapse_multiplicity"]==multiplicity
        assert row["positive_pairs"]+row["negative_pairs"]==edges
        assert case["stimulated"]["other_neuron_spikes"]==other
        for c in sim["cases"].values():
            assert "sources" not in c and c["exact_sparse_dense"]
            assert c["no_recurrence"]["other_neuron_spikes"]==c["no_stimulation"]["spikes"]==0
