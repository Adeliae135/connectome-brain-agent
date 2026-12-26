import hashlib,json
from pathlib import Path
import numpy as np
import pytest
from scipy.sparse import csr_matrix
from data.microconnectome.h01_hybrid_transport import prepare,project
from data.microconnectome.h01_sparse_transport import dense_frontier_transport

def test_hybrid_exact_all_paths_and_nonmutation():
    n=128
    m=csr_matrix((np.array([2,3,5,7,1],np.int64),([0,0,2,4,127],[1,3,3,0,127])),shape=(n,n))
    orig=m.copy();plan=prepare(m);t=m.T.tocsr()
    for a in [[],[0],[0,2],[0,1,2,4],list(range(n))]:
        x=np.array(a,np.int64)
        assert np.array_equal(project(plan,x),dense_frontier_transport(t,x))
    assert (m!=orig).nnz==0
    full=project(plan,np.arange(n,dtype=np.int64))
    full[:] = 0
    assert project(plan,np.arange(n,dtype=np.int64)).tolist()==[0,1,3,127]
    with pytest.raises(ValueError):plan.pre_index[0]=1
    with pytest.raises(ValueError):project(plan,np.array([1,0],np.int64))

def test_pinned_actual_hybrid_report():
    p=Path(__file__).resolve().parents[1]/"data/empirical/h01/h01_hybrid_transport_summary.json"
    b=p.read_bytes();assert hashlib.sha256(b).hexdigest()=="2e3927269515db6ca7b6a8bb2dd4b31625ce05d0b1c9a56a956888ef05aa1103"
    r=json.loads(b)
    assert r["segment_vertices"]==1638507 and r["directed_pairs"]==962391
    assert len(r["results"])==8 and r["prepared_extra_index_bytes"]>0
    for row in r["results"]:
        assert row["exact"] and row["steps"]==16 and row["repeats"]==5
        t=row["times_seconds"]
        assert all(len(v)==5 and all(x>0 for x in v) for v in t.values())
        assert row["hybrid_vs_full_wins"]==sum(x<y for x,y in zip(t["hybrid"],t["full"]))
        assert row["hybrid_vs_sparse_wins"]==sum(x<y for x,y in zip(t["hybrid"],t["sparse"]))
