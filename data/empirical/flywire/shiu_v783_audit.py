"""Audit pinned Shiu et al. FlyWire v783 author-model connectivity.

Research provenance only: predicted signed synapse multiplicity is not
measured conductance (nS), receptor polarity, delay, or cell dynamics.
Raw files are never committed or uploaded by this program.
"""
from __future__ import annotations
import argparse,csv,hashlib,json,urllib.request
from pathlib import Path
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

COMMIT="91bdd1e7dcf193f3e7ca5a8933497fcef63b7960"
BASE=f"https://raw.githubusercontent.com/philshiu/Drosophila_brain_model/{COMMIT}/"
PINS={
 "Completeness_783.csv":(3327347,'"4c620e3619865fdc15a43177d6b1851976aa1eb7d5a595025610876e2d61382d"',"bbb847a4cc2caaa7a16349722d220c087317b946d148d4d592d94d250617a311"),
 "Connectivity_783.parquet":(100804642,'"54e6c9219dfffe45434d9aae3f175db1afad76f76690c7e35d4b50dc34a5bdd9"',"efeb23fb99098e9c390f6869969b2a121a2ee92c833cfc45ecb2c1d8e1af0347"),
}
COLUMNS=("Presynaptic_ID","Postsynaptic_ID","Presynaptic_Index","Postsynaptic_Index","Connectivity","Excitatory","Excitatory x Connectivity")
N=138639;ROWS=15091983;MAX_BATCH=65536

def sha(path):
    with path.open("rb") as f:return hashlib.file_digest(f,"sha256").hexdigest()

def verify_file(path,name):
    size,_,digest=PINS[name]
    if path.stat().st_size!=size or sha(path)!=digest:raise ValueError("source size or hash mismatch")

def acquire(directory):
    directory.mkdir(parents=True,exist_ok=True)
    for name,(size,etag,digest) in PINS.items():
        p=directory/name
        if p.exists():
            verify_file(p,name);continue
        temp=p.with_suffix(p.suffix+".part")
        if temp.exists():raise FileExistsError("unverified partial file: preserve for audit")
        url=BASE+name;h=hashlib.sha256();n=0
        req=urllib.request.Request(url,headers={"If-Match":etag,"Accept-Encoding":"identity"})
        with urllib.request.urlopen(req,timeout=45) as r:
            if r.status!=200 or r.geturl()!=url or int(r.headers["Content-Length"])!=size or r.headers["ETag"]!=etag:
                raise ValueError("unexpected source metadata")
            with temp.open("xb") as f:
                while block:=r.read(1024*1024):
                    n+=len(block)
                    if n>size:raise ValueError("source exceeds pinned size")
                    h.update(block);f.write(block)
        if n!=size or h.hexdigest()!=digest or sha(temp)!=digest:raise ValueError("source integrity failure")
        temp.rename(p)

def read_ids(path,expected_n=N):
    with path.open(newline="",encoding="utf-8") as f:
        r=csv.reader(f)
        if next(r)!=["","Completed"]:raise ValueError("unexpected neuron schema")
        ids=[]
        for row in r:
            if len(row)!=2 or not row[0].isascii() or not row[0].isdecimal() or row[1]!="True":raise ValueError("invalid or incomplete neuron")
            i=int(row[0])
            if not 0<i<2**63 or len(ids)>=expected_n:raise ValueError("neuron bound")
            ids.append(i)
    if len(ids)!=expected_n or len(set(ids))!=expected_n:raise ValueError("incomplete or duplicate roster")
    return np.asarray(ids,dtype=np.int64)

def audit_graph(path,ids,expected_rows=ROWS):
    n=len(ids)
    if not 1<=n<=N or not 1<=expected_rows<=ROWS:raise ValueError("audit bounds")
    pf=pq.ParquetFile(path)
    if pf.metadata.num_rows!=expected_rows or pf.num_row_groups>1000:raise ValueError("unexpected row extent")
    schema=pf.schema_arrow
    if tuple(schema.names)!=COLUMNS+("__index_level_0__",) or any(schema.field(k).type!=pa.int64() for k in schema.names):
        raise ValueError("unexpected connectivity schema")
    degree=np.zeros(n,np.int64);indegree=np.zeros(n,np.int64)
    pos=np.zeros(n,bool);neg=np.zeros(n,bool)
    counts={-1:0,1:0};syns={-1:0,1:0}
    rows=total=pair_count=signed_pair_count=self_rows=0
    prev=-1;carry=np.empty(0,np.int64);minimum=2**63-1;maximum=0
    def unique(keys):
        u=np.unique(keys)
        return int(np.unique(u//2).size),len(u)
    for b in pf.iter_batches(batch_size=MAX_BATCH,columns=list(COLUMNS)):
        if any(c.null_count for c in b.columns):raise ValueError("null connection")
        a,z,i,j,c,e,w=(x.to_numpy(zero_copy_only=False) for x in b.columns)
        if not len(i):continue
        if not ((i>=0)&(i<n)&(j>=0)&(j<n)).all():raise ValueError("index out of roster")
        if not np.array_equal(ids[i],a) or not np.array_equal(ids[j],z):raise ValueError("root ID/index mismatch")
        if not ((c>0)&(c<=10**9)&np.isin(e,[-1,1])).all() or not np.array_equal(c*e,w):raise ValueError("invalid signed multiplicity")
        if int(i[0])<prev or (i[1:]<i[:-1]).any():raise ValueError("unexpected source order")
        prev=int(i[-1]);rows+=len(i)
        if rows>expected_rows:raise ValueError("row bound")
        total+=int(c.sum());self_rows+=int((i==j).sum())
        np.add.at(degree,i,1);np.add.at(indegree,j,1)
        pos[i[e==1]]=True;neg[i[e==-1]]=True
        for sign in (-1,1):
            m=e==sign;counts[sign]+=int(m.sum());syns[sign]+=int(c[m].sum())
        minimum=min(minimum,int(c.min()));maximum=max(maximum,int(c.max()))
        keys=np.concatenate((carry,(i*n+j)*2+(e==1).astype(np.int64)))
        m=keys//2//n==prev;p,q=unique(keys[~m]);pair_count+=p;signed_pair_count+=q
        carry=keys[m]
        if len(carry)>n*2:raise ValueError("unexpected repeated source extent")
    p,q=unique(carry);pair_count+=p;signed_pair_count+=q
    if rows!=expected_rows or pair_count!=rows or signed_pair_count!=rows:raise ValueError("duplicate or conflicting directed pairs")
    if total!=sum(syns.values()) or rows!=sum(counts.values()) or (pos&neg).any():raise ValueError("inconsistent model signs")
    return dict(neurons=n,completed_neurons=n,connection_rows=rows,unique_directed_pairs=pair_count,
      unique_signed_pairs=signed_pair_count,duplicate_rows=rows-pair_count,pair_sign_conflicts=signed_pair_count-pair_count,
      model_sign_rows={str(k):v for k,v in counts.items()},model_sign_synapses={str(k):v for k,v in syns.items()},
      synapse_multiplicity=total,self_rows=self_rows,root_index_mismatches=0,incomplete_endpoint_rows=0,
      source_mixed_sign=int((pos&neg).sum()),source_positive=int(pos.sum()),source_negative=int(neg.sum()),
      pre_nodes=int((degree>0).sum()),post_nodes=int((indegree>0).sum()),isolates=int(((degree==0)&(indegree==0)).sum()),
      min_count=minimum,max_count=maximum,pre_index_monotonic=True),degree

def induced_subset(path,ids,degree,neighbors=32):
    # Deterministic selection by largest source degree, ties by roster index.
    # Select largest counts from that source, not by simulated activity.
    if type(neighbors) is not int or not 1<=neighbors<=256:raise ValueError("bounded neighbor count")
    n=len(ids);source=int(np.argmax(degree));pf=pq.ParquetFile(path)
    edges=[]
    for b in pf.iter_batches(batch_size=MAX_BATCH,columns=list(COLUMNS[2:])):
        i,j,c,e,w=(x.to_numpy(zero_copy_only=False) for x in b.columns)
        m=(i==source)&(j!=source)
        edges.extend((int(t),int(k)) for t,k in zip(j[m],c[m],strict=True))
    chosen=[source]+[i for i,c in sorted(edges,key=lambda x:(-x[1],x[0]))[:neighbors]]
    chosen=sorted(set(chosen));mask=np.zeros(n,bool);mask[chosen]=True
    remap={i:k for k,i in enumerate(chosen)}
    rows=[]
    for b in pf.iter_batches(batch_size=MAX_BATCH,columns=list(COLUMNS[2:])):
        i,j,c,e,w=(x.to_numpy(zero_copy_only=False) for x in b.columns)
        m=mask[i]&mask[j]
        rows.extend([remap[int(a)],remap[int(z)],int(k),int(s),int(v)] for a,z,k,s,v in zip(i[m],j[m],c[m],e[m],w[m],strict=True))
    rows.sort()
    return dict(selection=f"max_out_degree_top{neighbors}_multiplicity_targets_induced",source_index=source,node_count=len(chosen),
        directed_pairs=len(rows),synapse_multiplicity=sum(x[2] for x in rows),
        model_positive_pairs=sum(x[3]==1 for x in rows),model_negative_pairs=sum(x[3]==-1 for x in rows),
        source_root_ids=[str(ids[i]) for i in chosen],
        model_rows=rows,columns=["pre_local","post_local","synapse_multiplicity","model_sign","signed_multiplicity"])

def run(directory):
    for name in PINS:verify_file(directory/name,name)
    ids=read_ids(directory/"Completeness_783.csv")
    graph=directory/"Connectivity_783.parquet"
    report,degree=audit_graph(graph,ids)
    subset=induced_subset(graph,ids,degree)
    return dict(kind="flywire_shiu_v783_structural_audit_v1",source_commit=COMMIT,
        source_hashes={k:v[2] for k,v in PINS.items()},species="Drosophila melanogaster",
        scope="author model transformed FlyWire v783, research structural only",
        graph=report,induced_subset=subset)

def summarize(report):
    if report["kind"]!="flywire_shiu_v783_structural_audit_v1":raise ValueError("unexpected audit kind")
    subset=report["induced_subset"]
    raw=json.dumps(subset,sort_keys=True,separators=(",",":"),allow_nan=False).encode()
    return dict(kind="flywire_shiu_v783_structural_summary_v1",source_commit=report["source_commit"],
        source_hashes=report["source_hashes"],species=report["species"],scope=report["scope"],graph=report["graph"],
        induced_subset={**{k:v for k,v in subset.items() if k not in ("source_root_ids","model_rows")},"exact_subset_sha256":hashlib.sha256(raw).hexdigest()})

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source-dir",type=Path,required=True);p.add_argument("--output",type=Path,required=True)
    p.add_argument("--download",action="store_true");p.add_argument("--summary-only",action="store_true");a=p.parse_args()
    if a.output.exists():raise FileExistsError("refuse overwrite")
    if a.download:acquire(a.source_dir)
    d=run(a.source_dir)
    if a.summary_only:d=summarize(d)
    a.output.parent.mkdir(parents=True,exist_ok=True)
    a.output.write_text(json.dumps(d,sort_keys=True,indent=2)+"\n")
if __name__=="__main__":main()
