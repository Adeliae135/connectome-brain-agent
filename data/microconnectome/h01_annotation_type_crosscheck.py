"""Check H01 C3 raw type labels against exact-coordinate visualization sample.

A spatially subsampled annotation index and raw export may have differences.
Geometry equality without shared annotation ID is not identity proof.
Mismatch blocks blanket raw-type polarity mapping.
"""
from __future__ import annotations
import argparse,hashlib,json,struct
from collections import Counter,defaultdict
from pathlib import Path
import numpy as np
from data.microconnectome.h01_unsigned_proof import SOURCE_SHA,SIZE,RECORDS
SOURCE_PREFIX="https://storage.googleapis.com/h01-release/"
PINS={
 "c3_library.json":(12428,"e77db7b5e2454062a8161563632e6a7b780fed88bac3e188fa8095fb4f53ccea",
   "assets/neuroglancer_states/20210729/c3_library.json"),
 "synapses-info.json":(5955,"3b81ffe96235db87df8c906cce615a386342fa28a8bc4d9b8ab18068d30cdd35",
   "data/20210729/c3/synapses/precomputed/info"),
 "synapse_spatial0.bin":(359900,"d12104abb1d2cd2cba1dfd7b207e1ca62bff50a68c12e2cd54a305af14277e1b",
   "data/20210729/c3/synapses/precomputed/spatial0/0_0_0")}
DT=np.dtype([("xyz","<f4",(6,)),("type","<u4")])

def parse_spatial(d):
    if len(d)<8:raise ValueError("missing annotation count")
    n=struct.unpack_from("<Q",d)[0]
    if not 1<=n<=10000 or len(d)!=8+36*n:raise ValueError("annotation extent")
    a=np.frombuffer(d,dtype=DT,count=n,offset=8)
    ids=np.frombuffer(d,dtype="<u8",count=n,offset=8+DT.itemsize*n)
    if not np.isfinite(a["xyz"]).all() or len(np.unique(ids))!=n or not np.isin(a["type"],[1,2]).all():raise ValueError("annotation values")
    return a

def verify_pins(directory):
    out={}
    for name,(size,digest,_) in PINS.items():
        p=directory/name
        d=p.read_bytes()
        if len(d)!=size or hashlib.sha256(d).hexdigest()!=digest:raise ValueError("source metadata hash")
        out[name]=d
    state=json.loads(out["c3_library.json"]);info=json.loads(out["synapses-info.json"])
    layers=[x for x in state["layers"] if x.get("source")=="precomputed://gs://h01-release/data/20210729/c3/synapses/precomputed"]
    if len(layers)!=1 or "prop_type() == uint(1)" not in layers[0]["shader"] or "vec3(0.,0.,1.)" not in layers[0]["shader"] or "vec3(1.,1.,0.)" not in layers[0]["shader"]:raise ValueError("display shader mismatch")
    if info["annotation_type"]!="LINE" or info["properties"]!=[{"id":"type","type":"uint32"}]:raise ValueError("annotation schema mismatch")
    return parse_spatial(out["synapse_spatial0.bin"])

def geometry(record):
    a=(record.get("pre_synaptic_site") or {}).get("centroid") or {}
    b=(record.get("post_synaptic_partner") or {}).get("centroid") or {}
    if any(type(c.get(k)) is not int for c in (a,b) for k in "xyz"):return None
    return tuple(np.asarray([a[k] for k in "xyz"]+[b[k] for k in "xyz"],np.float32).tolist())

def crosscheck(records,display):
    indexed=defaultdict(list)
    for row in display:indexed[tuple(row["xyz"].tolist())].append(int(row["type"]))
    raw=defaultdict(list);reverse=0;n=0
    for row in records:
        n+=1
        if n>RECORDS:raise ValueError("shard bound")
        k=geometry(row)
        if k is None:continue
        if k in indexed:raw[k].append(row.get("type"))
        rev=k[3:]+k[:3]
        if rev!=k and len(indexed.get(rev,()))==1:reverse+=1
    counts=Counter()
    ambiguous=0
    for k,types in raw.items():
        if len(types)!=1 or len(indexed[k])!=1:ambiguous+=1;continue
        counts[f"{types[0]}→{indexed[k][0]}"]+=1
    same=sum(n for k,n in counts.items() if k in ("1→1","2→2"))
    total=sum(counts.values())
    return dict(raw_records=n,display_annotations=len(display),display_type_counts={str(k):v for k,v in Counter(map(int,display["type"])).items()},
        exact_unique_directed_geometry_matches=total,ambiguous_geometry_keys=ambiguous,reverse_geometry_matches=reverse,
        type_pair_counts=dict(counts),concordant_codes=same,discordant_codes=total-same,
        raw_polarity_mapping_qualified=False)

def main():
    from fastavro import reader
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--source-dir",type=Path,required=True);p.add_argument("--output",type=Path,required=True);a=p.parse_args()
    if a.output.exists():raise FileExistsError("refuse overwrite")
    display=verify_pins(a.source_dir);shard=a.source_dir/"export000000000000"
    if shard.stat().st_size!=SIZE:raise ValueError("shard size")
    with shard.open("rb") as f:
        if hashlib.file_digest(f,"sha256").hexdigest()!=SOURCE_SHA:raise ValueError("shard hash")
    with shard.open("rb") as f:d=crosscheck(reader(f),display)
    if d["raw_records"]!=RECORDS:raise ValueError("record extent")
    out=dict(kind="h01_c3_annotation_type_crosscheck_v1",source_sha256=SOURCE_SHA,
        visualization_sources={k:dict(size=v[0],sha256=v[1],url=SOURCE_PREFIX+v[2]) for k,v in PINS.items()},result=d)
    with a.output.open("x") as f:json.dump(out,f,sort_keys=True,indent=2);f.write("\n")
if __name__=="__main__":main()
