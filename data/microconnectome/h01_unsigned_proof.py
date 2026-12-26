"""Unsigned structural signal reachability on one pinned H01 C3 Avro shard.
All vertices are segmentation IDs, not verified complete individual neurons.
No E/I inference, conductance, physiological simulation or whole-brain claim.
"""
from __future__ import annotations
import argparse,hashlib,json
from pathlib import Path
from collections import Counter,deque
import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components

SOURCE_SHA="e6176e0c282a408faa4c804bd63ab50998143f7203d0937cde13746b427123cd"
SIZE=197344616
RECORDS=998235
GENERATION="1691593249270082"
SOURCE_URL="https://storage.googleapis.com/h01-release/data/20210729/c3/synapses/exported/export000000000000?generation="+GENERATION

def read_shard(path:Path,*,require_pin=True):
    from fastavro import reader
    if require_pin:
        if path.stat().st_size!=SIZE:raise ValueError("source size mismatch")
        with path.open("rb") as f:
            if hashlib.file_digest(f,"sha256").hexdigest()!=SOURCE_SHA:raise ValueError("source hash mismatch")
    a=np.empty(RECORDS,np.int64);b=np.empty_like(a)
    n=valid=mpre=mpost=both=0;types=Counter();labels=Counter()
    with path.open("rb") as f:
        for x in reader(f):
            n+=1
            if n>RECORDS:raise ValueError("record bound")
            pre=x.get("pre_synaptic_site") or {};post=x.get("post_synaptic_partner") or {}
            i,j=pre.get("neuron_id"),post.get("neuron_id")
            mpre+=i is None;mpost+=j is None;both+=i is None and j is None
            types[str(x.get("type"))]+=1
            labels[str(pre.get("class_label"))+"→"+str(post.get("class_label"))]+=1
            if i is None or j is None:continue
            if type(i) is not int or type(j) is not int or not 0<i<2**63 or not 0<j<2**63:raise ValueError("invalid segmentation ID")
            a[valid]=i;b[valid]=j;valid+=1
    if require_pin and n!=RECORDS:raise ValueError("record count mismatch")
    if valid!=n-mpre-mpost+both:raise ValueError("endpoint count mismatch")
    return a[:valid],b[:valid],dict(records=n,valid_records=valid,missing_pre=mpre,missing_post=mpost,
        both_missing=both,raw_type_counts=dict(types),source_class_label_pairs=dict(labels))

def graph(a,b):
    if len(a)==0 or len(a)!=len(b):raise ValueError("empty or unequal endpoints")
    ids=np.unique(np.concatenate([a,b]));i=np.searchsorted(ids,a);j=np.searchsorted(ids,b)
    mat=csr_matrix((np.ones(len(i),dtype=np.int64),(i,j)),shape=(len(ids),len(ids)))
    mat.sum_duplicates();mat.sort_indices()
    if int(mat.sum())!=len(a):raise ValueError("edge multiplicity mismatch")
    return ids,mat

def bounded_subset(mat,limit=257):
    # Largest unique out-degree vertex, deterministic BFS sorted by local ID.
    if not 2<=limit<=257:raise ValueError("subset bound")
    degree=np.diff(mat.indptr);root=int(np.argmax(degree))
    chosen={root};q=deque([root])
    while q and len(chosen)<limit:
        i=q.popleft()
        for j in mat.indices[mat.indptr[i]:mat.indptr[i+1]]:
            j=int(j)
            if j not in chosen:
                chosen.add(j);q.append(j)
                if len(chosen)==limit:break
    chosen=np.asarray(sorted(chosen),np.int64)
    local=mat[chosen,:][:,chosen].tocsr();local.sort_indices()
    return chosen,local,int(np.searchsorted(chosen,root))

def reach(local,root,steps=8):
    # Binary message transport along annotated direction, not neuronal activation.
    if not 0<=root<local.shape[0] or not 1<=steps<=16:raise ValueError("reachability bounds")
    dense=local.toarray()!=0
    x=np.zeros(local.shape[0],bool);x[root]=True;a=x.copy();b=x.copy();seen=x.copy();history=[]
    for t in range(steps):
        a=np.asarray((local.T@a.astype(np.int64))>0)
        b=np.any(dense & b[:,None],axis=0)
        if not np.array_equal(a,b):raise ValueError("dense/sparse reachability mismatch")
        seen|=a
        history.append(dict(step=t+1,active_vertices=int(a.sum()),cumulative_vertices=int(seen.sum())))
    return history

def analyze(a,b,meta):
    ids,mat=graph(a,b)
    n=mat.shape[0];ind=np.diff(mat.tocsc().indptr);out=np.diff(mat.indptr)
    w,wlab=connected_components(mat,directed=True,connection="weak")
    s,slab=connected_components(mat,directed=True,connection="strong")
    chosen,local,root=bounded_subset(mat)
    r=reach(local,root)
    no_edge=reach(csr_matrix(local.shape,dtype=np.int64),root)
    # Local evidence digest derived from exact selected source segmentation IDs
    # and edge rows, not publishing either.
    co=local.tocoo()
    material=dict(source_ids=ids[chosen].tolist(),pairs=sorted(zip(co.row.tolist(),co.col.tolist(),co.data.tolist())),root=root)
    digest=hashlib.sha256(json.dumps(material,sort_keys=True,separators=(",",":")).encode()).hexdigest()
    return dict(kind="h01_c3_unsigned_structural_proof_v1",source_sha256=SOURCE_SHA,
       source_generation=GENERATION,source_url=SOURCE_URL,annotation=meta,
       graph=dict(segment_vertices=n,directed_pairs=mat.nnz,synapse_multiplicity=int(mat.sum()),
        self_pairs=int(np.count_nonzero(mat.diagonal())),max_unique_out_degree=int(out.max()),
        max_unique_in_degree=int(ind.max()),weak_components=int(w),largest_weak_component=int(np.bincount(wlab).max()),
        strong_components=int(s),largest_strong_component=int(np.bincount(slab).max()),
        reciprocal_directed_pairs=int(mat.sign().multiply(mat.T.sign()).nnz)),
       subset=dict(segment_vertices=len(chosen),directed_pairs=local.nnz,synapse_multiplicity=int(local.sum()),
        exact_subset_sha256=digest,dense_sparse_exact=True,forward_transport=r,no_edges=no_edge))
def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--source",type=Path,required=True);p.add_argument("--output",type=Path,required=True);a=p.parse_args()
    if a.output.exists():raise FileExistsError("refuse overwrite")
    x,y,meta=read_shard(a.source);d=analyze(x,y,meta)
    with a.output.open("x") as f:json.dump(d,f,sort_keys=True,indent=2);f.write("\n")
if __name__=="__main__":main()
