import hashlib,json
from pathlib import Path
import numpy as np
import pytest
from scipy.sparse import csr_matrix
from data.microconnectome.h01_sparse_transport import validate_csr,sparse_transport,dense_frontier_transport

def test_transport_exact_with_empty_rows_and_duplicates():
    m=csr_matrix((np.array([2,3,5,7],np.int64),([0,0,2,4],[1,3,3,0])),shape=(5,5))
    validate_csr(m)
    t=m.T.tocsr()
    for a in [[],[0],[1],[0,2],[0,1,2,4],list(range(5))]:
        x=np.array(a,np.int64)
        assert np.array_equal(sparse_transport(m,x),dense_frontier_transport(t,x))
    assert sparse_transport(m,np.array([0,2],np.int64)).tolist()==[1,3]
    with pytest.raises(ValueError):sparse_transport(m,np.array([2,0],np.int64))
    with pytest.raises(ValueError):sparse_transport(m,np.array([0,0],np.int64))
    huge=csr_matrix((np.array([2**62,2**62],np.int64),([0,1],[1,0])),shape=(2,2))
    with pytest.raises(ValueError):validate_csr(huge)

def test_pinned_actual_transport_evidence():
    p=Path(__file__).resolve().parents[1]/"data/empirical/h01/h01_sparse_transport_summary.json"
    b=p.read_bytes();assert hashlib.sha256(b).hexdigest()=="75000fa308f6063393f702752344d36628d7c3fadf352b1ee9cbace1b4f7c5bf"
    r=json.loads(b);assert r["segment_vertices"]==1638507 and r["directed_pairs"]==962391
    assert len(r["results"])==5
    for row in r["results"]:
        assert row["exact"] and row["steps"]==32 and row["repeats"]==5
        assert row["active_edge_visits"]<=row["full_edge_visits"]
        assert len(row["dense_seconds"])==len(row["sparse_seconds"])==5
        assert all(x>0 for x in row["dense_seconds"]+row["sparse_seconds"])
        assert row["sparse_wins"]==sum(x>y for x,y in zip(row["dense_seconds"],row["sparse_seconds"]))
