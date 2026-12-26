"""Bounded, release-specific annotation identity check via official sharded by_id.
No raw rows/IDs/geometry are published. Range-only public reads.
"""
from __future__ import annotations
import argparse,gzip,hashlib,io,json,struct,urllib.request
from pathlib import Path
from collections import Counter,defaultdict
from concurrent.futures import ThreadPoolExecutor
import numpy as np
from data.microconnectome.h01_annotation_type_crosscheck import DT,verify_pins,geometry
from data.microconnectome.h01_unsigned_proof import SOURCE_SHA,SIZE
BASE="https://storage.googleapis.com/h01-release/data/20210729/c3/synapses/precomputed/by_id/"
MINI_BITS=14;SHARD_BITS=4;PRESHIFT=10;INDEX_END=(1<<MINI_BITS)*16
def shard_for(id):
    import mmh3
    h=int.from_bytes(mmh3.hash_bytes(struct.pack("<Q",id>>PRESHIFT),seed=0,x64arch=False)[:8],"little")
    return (h>>MINI_BITS)&((1<<SHARD_BITS)-1),h&((1<<MINI_BITS)-1)

def decode_index(blob,target):
    if len(blob)==0 or len(blob)%24!=0 or len(blob)>2_000_000:raise ValueError("minishard extent")
    a=np.frombuffer(blob,dtype="<u8").reshape(3,-1)
    ids=0;offset=INDEX_END;previous=-1
    for delta,gap,size in zip(*a,strict=True):
        ids+=int(delta);offset+=int(gap)
        if ids<=previous or not 0<int(size)<=65536:raise ValueError("invalid index row")
        if ids==target:return offset,int(size)
        offset+=int(size);previous=ids
    raise KeyError("annotation absent")

def decode_annotation(d):
    if len(d)<36:raise ValueError("annotation extent")
    a=np.frombuffer(d,dtype=DT,count=1)[0];off=28
    ids=[]
    for _ in range(2):
        if off+4>len(d):raise ValueError("missing relationship count")
        n=struct.unpack_from("<I",d,off)[0];off+=4
        if n>256 or off+n*8>len(d):raise ValueError("relationship extent")
        v=struct.unpack_from(f"<{n}Q",d,off);off+=n*8;ids.append(v)
    if off!=len(d) or int(a["type"]) not in (1,2):raise ValueError("unexpected annotation data")
    return tuple(a["xyz"].tolist()),int(a["type"]),ids

def decompress(d,limit):
    with gzip.GzipFile(fileobj=io.BytesIO(d)) as f:r=f.read(limit+1)
    if len(r)>limit:raise ValueError("decoded extent")
    return r

def fetch_range(url,start,size,generation=None):
    if not 0<=start<2**63 or not 1<=size<=65536:raise ValueError("range bound")
    if generation:url+="?generation="+generation
    req=urllib.request.Request(url,headers={"Range":f"bytes={start}-{start+size-1}","Accept-Encoding":"identity"})
    with urllib.request.urlopen(req,timeout=30) as f:
        g=f.headers.get("x-goog-generation")
        hdr=f.headers.get("Content-Range","")
        if f.status!=206 or not hdr.startswith(f"bytes {start}-{start+size-1}/") or not g or (generation and generation!=g):
            raise ValueError("unexpected HTTP range metadata")
        d=f.read(size+1)
        if len(d)!=size:raise ValueError("range size mismatch")
    return d,g

def collect_matches(source_dir):
    from fastavro import reader
    display=verify_pins(source_dir)
    b=(source_dir/"synapse_spatial0.bin").read_bytes()
    ids=np.frombuffer(b,dtype="<u8",count=len(display),offset=8+len(display)*DT.itemsize)
    indexed=defaultdict(list)
    for r,aid in zip(display,ids,strict=True):
        indexed[tuple(r["xyz"].tolist())].append((int(aid),int(r["type"])))
    path=source_dir/"export000000000000"
    if path.stat().st_size!=SIZE:raise ValueError("shard size")
    with path.open("rb") as f:
        if hashlib.file_digest(f,"sha256").hexdigest()!=SOURCE_SHA:raise ValueError("shard hash")
    raw=defaultdict(list)
    with path.open("rb") as f:
        for row in reader(f):
            k=geometry(row)
            if k in indexed:
                u=row.get("pre_synaptic_site") or {};v=row.get("post_synaptic_partner") or {}
                raw[k].append([row.get("type"),u.get("neuron_id"),v.get("neuron_id")])
    result=[]
    for k,r in raw.items():
        if len(r)==len(indexed[k])==1:
            aid,dt=indexed[k][0];rt,pre,post=r[0]
            result.append(dict(annotation_id=aid,display_code=dt,raw_code=rt,pre=pre,post=post,geometry=list(k)))
    result.sort(key=lambda x:x["annotation_id"])
    if len(result)!=53:raise ValueError("geometry match extent")
    return result

def match_one(row,cache_dir,offline=False):
    aid=row["annotation_id"];shard,mini=shard_for(aid);url=BASE+f"{shard:x}.shard"
    directory=cache_dir/str(aid)
    if offline:
        g=(directory/"generation.txt").read_text()
        first,second,third=((directory/n).read_bytes() for n in ("index","minishard","annotation"))
    else:
        directory.mkdir()
        first,g=fetch_range(url,mini*16,16)
        start,end=struct.unpack("<QQ",first)
        if not 0<end-start<=65536:raise ValueError("minishard range outside bound")
        second,_=fetch_range(url,INDEX_END+start,end-start,g)
        off,size=decode_index(decompress(second,2_000_000),aid)
        third,_=fetch_range(url,off,size,g)
        for name,blob in zip(("index","minishard","annotation"),(first,second,third),strict=True):
            (directory/name).write_bytes(blob)
        (directory/"generation.txt").write_text(g)
    start,end=struct.unpack("<QQ",first)
    if end-start!=len(second):raise ValueError("cached minishard extent")
    _,size=decode_index(decompress(second,2_000_000),aid)
    if size!=len(third):raise ValueError("cached annotation extent")
    geo,code,related=decode_annotation(decompress(third,16384))
    exact_geometry=geo==tuple(row["geometry"])
    exact_code=code==row["display_code"]
    pre_match=related[0]==(row["pre"],)
    post_match=related[1]==(row["post"],)
    return dict(raw_code=row["raw_code"],display_code=row["display_code"],by_id_code=code,
       exact_geometry=exact_geometry,exact_display_code=exact_code,exact_pre_id=pre_match,exact_post_id=post_match,
       shard_generation=g,bytes_transferred=len(first)+len(second)+len(third),hashes={name:hashlib.sha256(blob).hexdigest() for name,blob in zip(("index","minishard","annotation"),(first,second,third),strict=True)})
def run(rows,cache_dir,offline=False):
    if len(rows)!=53:raise ValueError("expected previous unique geometry matches")
    eligible=[r for r in sorted(rows,key=lambda x:x["annotation_id"]) if r["pre"] is not None and r["post"] is not None]
    disagree=[r for r in eligible if r["raw_code"]!=r["display_code"]]
    agree=[r for r in eligible if r["raw_code"]==r["display_code"]]
    chosen=disagree+agree[:3]
    if not 1<=len(chosen)<=8:raise ValueError("selection bound")
    with ThreadPoolExecutor(max_workers=3) as pool:
        results=list(pool.map(lambda r:match_one(r,cache_dir,offline),chosen))
    linked=[r for r in results if all(r[k] for k in ("exact_geometry","exact_display_code","exact_pre_id","exact_post_id"))]
    return dict(kind="h01_c3_annotation_identity_range_v1",source_geometry_matches=len(rows),complete_endpoint_matches=len(eligible),
        chosen=len(chosen),chosen_discordant=len(disagree),chosen_concordant=len(chosen)-len(disagree),
        all_four_checks_exact=len(linked),linked_code_pair_counts=dict(Counter(f'{r["raw_code"]}→{r["by_id_code"]}' for r in linked)),
        bytes_transferred=sum(r["bytes_transferred"] for r in results),
        raw_mapping_qualified=False,results=results)
def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--source-dir",type=Path,required=True);p.add_argument("--offline",action="store_true");p.add_argument("--cache",type=Path,required=True);p.add_argument("--output",type=Path,required=True);a=p.parse_args()
    if a.output.exists():raise FileExistsError("refuse overwrite")
    data=run(collect_matches(a.source_dir),a.cache,a.offline)
    with a.output.open("x") as f:json.dump(data,f,sort_keys=True,indent=2);f.write("\n")
if __name__=="__main__":main()
