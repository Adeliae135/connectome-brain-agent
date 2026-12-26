"""Activity-aware unsigned CSR projection, prepared graph with exact outputs.
No physiological neural states or polarity. Experimental opt-in graph primitive.
"""
from __future__ import annotations
import argparse,json,time,platform
from pathlib import Path
from dataclasses import dataclass
import numpy as np
from scipy.sparse import csr_matrix
from data.microconnectome.h01_unsigned_proof import read_shard,graph,SOURCE_SHA
from data.microconnectome.h01_sparse_transport import validate_csr,validate_active,sparse_transport,dense_frontier_transport

@dataclass(frozen=True)
class HybridPlan:
    matrix:csr_matrix
    pre_index:np.ndarray
    all_destinations:np.ndarray

def prepare(m):
    validate_csr(m)
    if m.shape[0]>np.iinfo(np.int32).max:raise ValueError("source-index extent")
    # Caller graph is never mutated. Precomputed arrays own their bytes.
    own=m.copy()
    pre=np.repeat(np.arange(m.shape[0],dtype=np.int32),np.diff(m.indptr))
    all_dest=np.unique(m.indices).astype(np.int64,copy=True)
    for a in (own.data,own.indices,own.indptr,pre,all_dest):a.flags.writeable=False
    return HybridPlan(own,pre,all_dest)

def project(plan,active):
    n=plan.matrix.shape[0]
    validate_active(active,n)
    if len(active)==n:return plan.all_destinations.copy()
    if len(active)*100<=n:return sparse_transport(plan.matrix,active)
    # Full source-row scan using compact boolean masks, no repeated row-index
    # expansion or sorting in higher-activity regimes.
    marks=np.zeros(n,bool);marks[active]=True
    targets=plan.matrix.indices[marks[plan.pre_index]]
    post=np.zeros(n,bool);post[targets]=True
    return np.flatnonzero(post).astype(np.int64,copy=False)

def bench(m,steps=16,repeats=5):
    validate_csr(m);n=m.shape[0];transpose=m.T.tocsr()
    tic=time.perf_counter();plan=prepare(m);prep=time.perf_counter()-tic
    rng=np.random.default_rng(74316);results=[]
    for ratio in (.0001,.001,.01,.05,.1,.25,.5,1.):
        k=max(1,round(n*ratio))
        active=([np.arange(n,dtype=np.int64)]*steps if k==n else
                [np.sort(rng.choice(n,k,replace=False)).astype(np.int64) for _ in range(steps)])
        funcs={"full":lambda a:dense_frontier_transport(transpose,a),
               "sparse":lambda a:sparse_transport(m,a),"hybrid":lambda a:project(plan,a)}
        for a in active:
            ref=funcs["full"](a)
            if not all(np.array_equal(ref,funcs[x](a)) for x in ("sparse","hybrid")):raise ValueError("exactness fail")
        times={k:[] for k in funcs}
        names=tuple(funcs)
        for rep in range(repeats):
            outputs={}
            order=names[rep%3:]+names[:rep%3]
            for name in order:
                tic=time.perf_counter();c=0
                for a in active:c+=len(funcs[name](a))
                times[name].append(time.perf_counter()-tic);outputs[name]=c
            if len(set(outputs.values()))!=1:raise ValueError("timed count mismatch")
        rate={k:steps/float(np.median(v)) for k,v in times.items()}
        row=dict(active_ratio=ratio,active_vertices=k,steps=steps,repeats=repeats,exact=True,
                 times_seconds=times,rates_per_second=rate,
                 hybrid_vs_full_wins=sum(x<y for x,y in zip(times["hybrid"],times["full"],strict=True)),
                 hybrid_vs_sparse_wins=sum(x<y for x,y in zip(times["hybrid"],times["sparse"],strict=True)))
        results.append(row)
    return dict(prep_seconds=prep,prepared_extra_index_bytes=plan.pre_index.nbytes+plan.all_destinations.nbytes,
        prepared_graph_copy_bytes=plan.matrix.data.nbytes+plan.matrix.indices.nbytes+plan.matrix.indptr.nbytes,results=results)

def main():
    import scipy
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--source",type=Path,required=True);p.add_argument("--output",type=Path,required=True);a=p.parse_args()
    if a.output.exists():raise FileExistsError("refuse overwrite")
    x,y,_=read_shard(a.source);_,m=graph(x,y)
    d=dict(kind="h01_hybrid_transport_speed_v1",source_sha256=SOURCE_SHA,segment_vertices=m.shape[0],
       directed_pairs=m.nnz,synapse_multiplicity=int(m.sum()),numpy=np.__version__,scipy=scipy.__version__,platform=platform.platform(),**bench(m))
    with a.output.open("x") as f:json.dump(d,f,sort_keys=True,indent=2);f.write("\n")
if __name__=="__main__":main()
