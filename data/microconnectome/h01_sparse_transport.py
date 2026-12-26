"""Exact unsigned active-frontier transport on a CSR directed graph.
Not a neuronal simulator, no inferred excitation/inhibition or learned weight.
"""
from __future__ import annotations
import argparse,hashlib,json,platform,time
from pathlib import Path
import numpy as np
from scipy.sparse import csr_matrix
from data.microconnectome.h01_unsigned_proof import read_shard,graph,SOURCE_SHA

def validate_csr(m):
    if not isinstance(m,csr_matrix) or m.shape[0]!=m.shape[1] or not m.has_canonical_format:raise ValueError("canonical square CSR required")
    if np.any(m.data<=0) or m.dtype!=np.int64:raise ValueError("positive integer multiplicity required")
    if m.nnz and int(m.data.max())*m.nnz>np.iinfo(np.int64).max:raise ValueError("multiplicity overflow bound")
    return m

def validate_active(a,n):
    if not isinstance(a,np.ndarray) or a.ndim!=1 or a.dtype.kind not in "iu":raise ValueError("integer active list")
    if a.size and (a[0]<0 or a[-1]>=n or np.any(a[1:]<=a[:-1])):raise ValueError("sorted unique active indices required")

def sparse_transport(m,active):
    """Return sorted unique destination indices; only active outgoing rows."""
    validate_active(active,m.shape[0])
    starts=m.indptr[active];lengths=m.indptr[active+1]-starts
    total=int(lengths.sum(dtype=np.int64))
    if not total:return np.empty(0,dtype=np.int64)
    end=np.cumsum(lengths,dtype=np.int64)
    row_start=np.repeat(starts.astype(np.int64)-(end-lengths),lengths)
    edge_index=row_start+np.arange(total,dtype=np.int64)
    return np.unique(m.indices[edge_index]).astype(np.int64,copy=False)

def dense_frontier_transport(transpose,active):
    n=transpose.shape[0];validate_active(active,n)
    x=np.zeros(n,np.int64);x[active]=1
    return np.flatnonzero(transpose@x).astype(np.int64,copy=False)

def bench(m,*,steps=32,repeats=5):
    validate_csr(m);n=m.shape[0];t=m.T.tocsr();rng=np.random.default_rng(2715)
    rows=[]
    for ratio in (.0001,.001,.01,.1,1.0):
        k=max(1,round(n*ratio));active=[np.sort(rng.choice(n,size=k,replace=False)).astype(np.int64) if k<n else np.arange(n,dtype=np.int64) for _ in range(steps)]
        visited=sum(int((m.indptr[a+1]-m.indptr[a]).sum(dtype=np.int64)) for a in active)
        # Warm and verify each exact destination set (including empty).
        for a in active:
            if not np.array_equal(sparse_transport(m,a),dense_frontier_transport(t,a)):raise ValueError("frontier mismatch")
        times={"dense":[],"sparse":[]}
        funcs={"dense":lambda a:dense_frontier_transport(t,a),"sparse":lambda a:sparse_transport(m,a)}
        sums={}
        for rep in range(repeats):
            for name in (("dense","sparse") if rep%2==0 else ("sparse","dense")):
                tic=time.perf_counter();total=0
                for a in active:total+=len(funcs[name](a))
                elapsed=time.perf_counter()-tic
                if elapsed<=0:raise ValueError("invalid timer")
                times[name].append(elapsed);sums[name]=total
            if sums["dense"]!=sums["sparse"]:raise ValueError("timed result mismatch")
        d=float(np.median(times["dense"]));s=float(np.median(times["sparse"]))
        rows.append(dict(active_ratio=ratio,active_count=k,steps=steps,repeats=repeats,exact=True,
            full_edge_visits=m.nnz*steps,active_edge_visits=visited,destination_count=sums["sparse"],
            dense_seconds=times["dense"],sparse_seconds=times["sparse"],
            dense_projections_per_second=steps/d,sparse_projections_per_second=steps/s,
            paired_speedup=[x/y for x,y in zip(times["dense"],times["sparse"],strict=True)],
            sparse_wins=sum(x>y for x,y in zip(times["dense"],times["sparse"],strict=True))))
    return rows

def main():
    import scipy
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--source",type=Path,required=True);p.add_argument("--output",type=Path,required=True);a=p.parse_args()
    if a.output.exists():raise FileExistsError("refuse overwrite")
    x,y,_=read_shard(a.source);_,m=graph(x,y)
    d=dict(kind="h01_actual_unsigned_transport_speed_v1",source_sha256=SOURCE_SHA,segment_vertices=m.shape[0],
        directed_pairs=m.nnz,synapse_multiplicity=int(m.sum()),numpy=np.__version__,scipy=scipy.__version__,
        platform=platform.platform(),processor=platform.processor(),results=bench(m))
    with a.output.open("x") as f:json.dump(d,f,sort_keys=True,indent=2);f.write("\n")
if __name__=="__main__":main()
