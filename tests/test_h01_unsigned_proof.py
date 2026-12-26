import hashlib,json
from pathlib import Path
import numpy as np
from data.microconnectome.h01_unsigned_proof import graph,bounded_subset,reach,analyze

def test_directed_unsigned_reach_and_counts():
    a=np.array([10,10,10,20,30],dtype=np.int64)
    b=np.array([20,20,30,40,40],dtype=np.int64)
    ids,m=graph(a,b);assert ids.tolist()==[10,20,30,40]
    assert m.nnz==4 and int(m.sum())==5
    chosen,local,root=bounded_subset(m,limit=4)
    h=reach(local,root,steps=3)
    assert [x["active_vertices"] for x in h]==[2,1,0]
    assert [x["cumulative_vertices"] for x in h]==[3,4,4]
    r=analyze(a,b,{"records":5})
    assert r["subset"]["dense_sparse_exact"]
    assert r["graph"]["largest_weak_component"]==4
    assert r["graph"]["largest_strong_component"]==1
    assert all(x["active_vertices"]==0 for x in r["subset"]["no_edges"])

def test_pinned_shard_aggregate():
    p=Path(__file__).resolve().parents[1]/"data/empirical/h01/h01_unsigned_summary.json"
    raw=p.read_bytes()
    assert hashlib.sha256(raw).hexdigest()=="b006d16d6f9c7c9ad7415692b9b60fa02dfaaa10afc15ea65e2cdcc3046a1175"
    d=json.loads(raw);a=d["annotation"];g=d["graph"];s=d["subset"]
    assert a["records"]==998235 and a["valid_records"]==962656
    assert a["missing_pre"]==13235 and a["missing_post"]==22344 and a["both_missing"]==0
    assert sum(a["source_class_label_pairs"].values())==a["records"]
    assert g["segment_vertices"]==1638507 and g["directed_pairs"]==962391
    assert g["synapse_multiplicity"]==962656 and g["largest_strong_component"]==9
    assert g["largest_weak_component"]==932 and g["reciprocal_directed_pairs"]==54
    assert s["segment_vertices"]==228 and s["directed_pairs"]==238 and s["synapse_multiplicity"]==250
    assert s["forward_transport"][-1]["cumulative_vertices"]==228
    assert s["dense_sparse_exact"] and all(x["active_vertices"]==0 for x in s["no_edges"])
    assert "source_ids" not in s and "pairs" not in s
