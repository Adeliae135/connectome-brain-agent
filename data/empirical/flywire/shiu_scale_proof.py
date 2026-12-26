"""Bounded scale ladder on the same pinned source model; aggregate output only."""
from __future__ import annotations
import argparse,hashlib,json
from pathlib import Path
from data.empirical.flywire.shiu_v783_audit import PINS,COMMIT,verify_file,read_ids,audit_graph,induced_subset
from data.empirical.flywire.shiu_subset_lif import benchmark

def scale(source_dir:Path):
    for name in PINS:verify_file(source_dir/name,name)
    ids=read_ids(source_dir/"Completeness_783.csv"); path=source_dir/"Connectivity_783.parquet"
    graph,degree=audit_graph(path,ids)
    results={}
    for count in (32,128,256):
        s=induced_subset(path,ids,degree,neighbors=count)
        digest=hashlib.sha256(json.dumps(s,sort_keys=True,separators=(",",":"),allow_nan=False).encode()).hexdigest()
        if s["node_count"]!=count+1:raise ValueError("incomplete structural scale")
        b=benchmark(s)
        # Check identity before removing redundant digest and local source indices.
        if b.pop("subset_sha256")!=digest:raise ValueError("subset identity mismatch")
        for c in b["cases"].values():c["source_count"]=len(c.pop("sources"))
        results[str(count+1)]=dict(subset_sha256=digest,
            synapse_multiplicity=s["synapse_multiplicity"],positive_pairs=s["model_positive_pairs"],
            negative_pairs=s["model_negative_pairs"],simulation=b)
    return dict(kind="flywire_shiu_scale_proof_v1",source_commit=COMMIT,
        source_hashes={k:v[2] for k,v in PINS.items()},full_graph_neurons=graph["neurons"],results=results)
def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--source-dir",type=Path,required=True);p.add_argument("--output",type=Path,required=True);a=p.parse_args()
    if a.output.exists():raise FileExistsError("refuse overwrite")
    d=scale(a.source_dir)
    with a.output.open("x") as f:json.dump(d,f,sort_keys=True,indent=2);f.write("\n")
if __name__=="__main__":main()
