"""Provenance-aware ingestion of public microconnectome exports."""
from __future__ import annotations
import csv, hashlib, json, math
from collections import defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Iterable, Mapping, Optional

POLARITY = {"e":"excitatory","exc":"excitatory","excitatory":"excitatory",
            "i":"inhibitory","inh":"inhibitory","inhibitory":"inhibitory",
            "":"unknown","unknown":"unknown","none":"unknown","null":"unknown"}

@dataclass(frozen=True)
class DatasetMetadata:
    dataset_id: str
    species: str
    modality: str
    scale: str
    source_url: str
    license: str = "verify-source-license"
    citation: str = ""
    subject_or_sample: str = ""
    release: str = ""
    notes: str = ""

    def validate(self):
        if not self.dataset_id.strip() or not self.species.strip():
            raise ValueError("dataset_id and species are required")
        if self.scale not in {"micro","meso","macro"}:
            raise ValueError("scale must be micro, meso, or macro")
        if not self.modality.strip() or not self.source_url.startswith(("https://","http://")):
            raise ValueError("modality and http(s) source_url are required")

def sha256_file(path):
    digest=hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda:f.read(1024*1024),b""): digest.update(chunk)
    return digest.hexdigest()

def load_records(path, file_format=None):
    path=Path(path); fmt=(file_format or path.suffix.lstrip(".")).lower()
    if fmt=="csv":
        with path.open(encoding="utf-8-sig",newline="") as f: return list(csv.DictReader(f))
    if fmt in {"jsonl","ndjson"}:
        rows=[]
        with path.open(encoding="utf-8") as f:
            for n,line in enumerate(f,1):
                if line.strip():
                    row=json.loads(line)
                    if not isinstance(row,dict): raise ValueError(f"JSONL line {n} must be an object")
                    rows.append(row)
        return rows
    if fmt=="json":
        value=json.loads(path.read_text(encoding="utf-8"))
        if isinstance(value,dict): value=value.get("records",value.get("data"))
        if not isinstance(value,list) or any(not isinstance(x,dict) for x in value):
            raise ValueError("JSON must be a list of objects or contain records/data list")
        return value
    if fmt=="avro":
        try: from fastavro import reader
        except ImportError as exc: raise RuntimeError("Avro requires pip install fastavro") from exc
        with path.open("rb") as f: return [dict(x) for x in reader(f)]
    raise ValueError(f"Unsupported input format: {fmt}")

def normalize_records(records, metadata, *, pre_field="pre_pt_root_id",
                      post_field="post_pt_root_id", polarity_field=None,
                      synapse_id_field=None, weight_field=None, polarity_mapping=None):
    """Normalize source records. Polarity remains unknown unless explicitly mapped."""
    metadata.validate(); synapses=[]; nodes={}; seen=set()
    for n,row in enumerate(records,1):
        pre=row.get(pre_field); post=row.get(post_field)
        if pre is None or post is None: raise ValueError(f"Record {n}: missing pre/post IDs")
        pre,post=str(pre),str(post)
        sid=str(row.get(synapse_id_field,f"row:{n}")) if synapse_id_field else f"row:{n}"
        if sid in seen: raise ValueError(f"Duplicate synapse identifier: {sid}")
        seen.add(sid)
        try: weight=float(row.get(weight_field,1.0)) if weight_field else 1.0
        except (TypeError,ValueError) as exc: raise ValueError(f"Record {n}: invalid weight") from exc
        if not math.isfinite(weight) or weight<=0: raise ValueError(f"Record {n}: weight must be finite and positive")
        raw=row.get(polarity_field) if polarity_field else None
        key=str(raw if raw is not None else "unknown").strip().lower()
        if polarity_mapping and key in polarity_mapping: key=str(polarity_mapping[key]).lower()
        if key not in POLARITY: raise ValueError(f"Unknown polarity {raw!r}; provide an explicit mapping")
        polarity=POLARITY[key]
        synapses.append({"dataset_id":metadata.dataset_id,"species":metadata.species,
                         "synapse_id":sid,"pre_id":pre,"post_id":post,
                         "polarity":polarity,"weight":weight,"source_record":n})
        nodes.setdefault(pre,{"node_id":pre}); nodes.setdefault(post,{"node_id":post})
    if not synapses: raise ValueError("No synapses were imported")
    return synapses,list(nodes.values())

def load_atlas_mapping(path):
    mapping={}
    with Path(path).open(encoding="utf-8-sig",newline="") as f:
        for row in csv.DictReader(f):
            node=str(row.get("node_id","")).strip()
            if not node: raise ValueError("Atlas mapping row has no node_id")
            if node in mapping: raise ValueError(f"Duplicate atlas mapping for {node}")
            mapping[node]={k:str(row.get(k,"") or "") for k in
                ("atlas_id","region_id","region_name","hemisphere","layer","mapping_method","confidence")}
    return mapping

def validate_dataset_compatibility(metadata_items: Iterable[DatasetMetadata]):
    items=list(metadata_items)
    if len({x.species.lower() for x in items})>1:
        raise ValueError("Cannot merge cell-level graphs across species")
    if len({x.dataset_id for x in items})!=len(items): raise ValueError("dataset_id values must be unique")
    if len({x.scale for x in items})>1:
        raise ValueError("Cannot merge graphs with different scale (micro/meso/macro) as if node identity were shared")

def build_connectome(synapses,nodes,metadata,output_dir,*,atlas_mapping=None,input_path=None):
    """Write directed edges, separate E/I/unknown CSR matrices, and provenance."""
    metadata.validate(); out=Path(output_dir); out.mkdir(parents=True,exist_ok=True)
    node_ids=sorted({str(x["node_id"]) for x in nodes}); index={x:i for i,x in enumerate(node_ids)}
    counts=defaultdict(lambda:{"excitatory":0.0,"inhibitory":0.0,"unknown":0.0,"synapse_count":0})
    for edge in synapses:
        if edge["dataset_id"]!=metadata.dataset_id or edge["species"]!=metadata.species:
            raise ValueError("Synapse provenance does not match dataset metadata")
        b=counts[(str(edge["pre_id"]),str(edge["post_id"]))]
        b[edge["polarity"]]+=float(edge["weight"]); b["synapse_count"]+=1
    node_fields=["node_id","dataset_id","species","atlas_id","region_id","region_name","hemisphere","layer","mapping_method","confidence"]
    with (out/"nodes.csv").open("w",encoding="utf-8",newline="") as f:
        w=csv.DictWriter(f,fieldnames=node_fields); w.writeheader()
        for node in node_ids:
            m=dict((atlas_mapping or {}).get(node,{}))
            w.writerow({"node_id":node,"dataset_id":metadata.dataset_id,"species":metadata.species,
                        **{k:m.get(k,"") for k in node_fields[3:]}})
    edge_fields=["pre_id","post_id","excitatory_weight","inhibitory_weight","unknown_weight","net_signed_weight","synapse_count"]
    with (out/"edges.csv").open("w",encoding="utf-8",newline="") as f:
        w=csv.DictWriter(f,fieldnames=edge_fields); w.writeheader()
        for (pre,post),b in sorted(counts.items()):
            w.writerow({"pre_id":pre,"post_id":post,"excitatory_weight":b["excitatory"],
                "inhibitory_weight":b["inhibitory"],"unknown_weight":b["unknown"],
                "net_signed_weight":b["excitatory"]-b["inhibitory"],"synapse_count":b["synapse_count"]})
    try:
        import numpy as np
        from scipy.sparse import coo_matrix,save_npz
    except ImportError as exc: raise RuntimeError("Sparse matrix export requires numpy and scipy") from exc
    rows=[]; cols=[]; e=[]; i=[]; u=[]
    for (pre,post),b in counts.items():
        rows.append(index[pre]); cols.append(index[post]); e.append(b["excitatory"]); i.append(b["inhibitory"]); u.append(b["unknown"])
    shape=(len(node_ids),len(node_ids))
    for name,data in (("excitatory",e),("inhibitory",i),("unknown_polarity",u)):
        save_npz(out/f"{name}.npz",coo_matrix((np.asarray(data,dtype=np.float32),(rows,cols)),shape=shape).tocsr())
    (out/"node_index.json").write_text(json.dumps(index,indent=2),encoding="utf-8")
    manifest={"schema_version":"1.0","metadata":asdict(metadata),
      "input_sha256":sha256_file(input_path) if input_path else None,
      "counts":{"nodes":len(node_ids),"unique_directed_pairs":len(counts),"synapse_records":len(synapses),
        "excitatory_records":sum(x["polarity"]=="excitatory" for x in synapses),
        "inhibitory_records":sum(x["polarity"]=="inhibitory" for x in synapses),
        "unknown_polarity_records":sum(x["polarity"]=="unknown" for x in synapses)},
      "atlas_mapped_nodes":sum(x in (atlas_mapping or {}) for x in node_ids),
      "files":["nodes.csv","edges.csv","excitatory.npz","inhibitory.npz","unknown_polarity.npz","node_index.json"],
      "limitations":["A dense EM volume is a sample, not a whole human brain connectome.",
        "Automated segmentation and synapse annotations may contain merge/split/detection errors.",
        "Unknown polarity is retained and never inferred.",
        "Atlas mapping is applied only from an explicit mapping table.",
        "EM connectivity does not itself establish functional activity."]}
    (out/"manifest.json").write_text(json.dumps(manifest,indent=2),encoding="utf-8")
    return manifest
