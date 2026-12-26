"""Conservative exact-ID soma linkage on H01 public C3 releases.

Same C3 segmentation family, but soma table and synapse export have distinct
dates. Only unambiguous, identical strict/manual representatives are accepted
as conservative soma-linked IDs. Source taxonomy does not establish physiology.
"""
from __future__ import annotations
import argparse,csv,hashlib,json
from collections import Counter,defaultdict
from pathlib import Path
import numpy as np
from data.microconnectome.h01_unsigned_proof import read_shard,graph,SOURCE_SHA
SOMA_SHA="cc38c8670bbeb3d61f58af44a529392111a59196ca0b9e0f74849b0afe1ffaff"
SOMA_SIZE=6258384
SOMA_GENERATION="1634603773378964"
SOMA_URL="https://storage.googleapis.com/h01-release/data/20210601/c3/tables/somas.csv?generation="+SOMA_GENERATION
FIELDS=("soma_id","base_seg_id","c2_rep_strict","c2_rep_manual","c3_rep_strict","c3_rep_manual","proofread_104_rep","x","y","z","celltype","layer")
NEURON_TYPES={"PYRAMIDAL","INTERNEURON","SPINY_ATYPICAL","UNCLASSIFIED_NEURON","SPINY_STELLATE"}

def integer(s):
    if not isinstance(s,str) or not s.isascii() or not s.isdecimal():return None
    n=int(s)
    return n if 0<n<2**63 else None

def load_somas(path,*,require_pin=True):
    if require_pin:
        if path.stat().st_size!=SOMA_SIZE:raise ValueError("soma size")
        with path.open("rb") as f:
            if hashlib.file_digest(f,"sha256").hexdigest()!=SOMA_SHA:raise ValueError("soma hash")
    strict=defaultdict(list);manual=defaultdict(list);counts=Counter();soma_ids=set()
    with path.open(newline="",encoding="utf-8") as f:
        r=csv.DictReader(f)
        if tuple(r.fieldnames)!=FIELDS:raise ValueError("soma schema")
        for row in r:
            soma=integer(row["soma_id"])
            if soma is None or soma in soma_ids:raise ValueError("invalid soma ID")
            soma_ids.add(soma);counts[row["celltype"]]+=1
            if len(soma_ids)>100000:raise ValueError("soma count bound")
            for key,d in (("c3_rep_strict",strict),("c3_rep_manual",manual)):
                rep=integer(row[key])
                if rep is not None:d[rep].append((soma,row["celltype"],row["layer"]))
    if require_pin and len(soma_ids)!=49379:raise ValueError("unexpected soma row extent")
    matched={i:v[0] for i,v in strict.items() if len(v)==1 and manual.get(i)==v}
    return matched,dict(rows=len(soma_ids),type_counts=dict(counts),strict_distinct=len(strict),manual_distinct=len(manual),
        strict_ambiguous=sum(len(v)>1 for v in strict.values()),manual_ambiguous=sum(len(v)>1 for v in manual.values()),
        equal_unique_representatives=len(matched),equal_unique_neuron_type=sum(v[1] in NEURON_TYPES for v in matched.values()))

def link(a,b,matched,stats):
    ids,mat=graph(a,b)
    present=set(map(int,ids))&matched.keys()
    soma_present=np.asarray([int(x) in present for x in ids])
    neuron=np.asarray([int(x) in present and matched[int(x)][1] in NEURON_TYPES for x in ids])
    named=np.asarray([int(x) in present and matched[int(x)][1] in {"PYRAMIDAL","INTERNEURON"} for x in ids])
    def summarize(mask):
        sub=mat[mask,:][:,mask].tocsr();co=sub.tocoo();sel=ids[mask]
        type_pairs=Counter();mult=Counter()
        for i,j,w in zip(co.row,co.col,co.data,strict=True):
            k=matched[int(sel[i])][1]+"→"+matched[int(sel[j])][1]
            type_pairs[k]+=1;mult[k]+=int(w)
        return dict(linked_vertices=int(mask.sum()),directed_pairs=sub.nnz,synapse_multiplicity=int(sub.sum()),
                    connected_vertices=int(((np.diff(sub.indptr)+np.diff(sub.tocsc().indptr))>0).sum()),
                    source_type_pair_counts=dict(type_pairs),source_type_pair_multiplicity=dict(mult))
    return dict(kind="h01_c3_soma_link_proof_v1",source_sha256=SOURCE_SHA,soma_sha256=SOMA_SHA,
       soma_generation=SOMA_GENERATION,soma_url=SOMA_URL,
       soma_table=stats,full_graph_segment_vertices=len(ids),matched_type_counts=dict(Counter(matched[i][1] for i in present)),
       soma_graph=summarize(soma_present),source_neuron_type_graph=summarize(neuron),
       named_pyramidal_interneuron_graph=summarize(named))

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--synapses",type=Path,required=True);p.add_argument("--somas",type=Path,required=True);p.add_argument("--output",type=Path,required=True);a=p.parse_args()
    if a.output.exists():raise FileExistsError("refuse overwrite")
    x,y,_=read_shard(a.synapses);m,stats=load_somas(a.somas)
    with a.output.open("x") as f:json.dump(link(x,y,m,stats),f,sort_keys=True,indent=2);f.write("\n")
if __name__=="__main__":main()
