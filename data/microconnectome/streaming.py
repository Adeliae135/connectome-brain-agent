"""Streaming ingestion backend for large Avro/CSV connectomics exports.

SQLite is the canonical staging graph so large synapse tables are not held in
Python lists. Sparse matrix export is optional because it can require substantial
RAM for large edge sets.
"""
import csv
import hashlib
import json
import math
import sqlite3
from pathlib import Path

from .pipeline import DatasetMetadata, load_atlas_mapping

_POLARITY={"e":"excitatory","exc":"excitatory","excitatory":"excitatory",
           "i":"inhibitory","inh":"inhibitory","inhibitory":"inhibitory",
           "":"unknown","unknown":"unknown","none":"unknown","null":"unknown"}

def _avro_files(path):
    """Find Avro object-container files by magic bytes, not filename suffix."""
    path=Path(path)
    if path.is_file():
        candidates=[path]
    elif path.is_dir():
        candidates=sorted(p for p in path.rglob("*") if p.is_file())
    else:
        raise FileNotFoundError(path)
    files=[]
    for item in candidates:
        with item.open("rb") as f:
            magic=f.read(4)
        if magic==b"Obj\\x01":
            files.append(item)
        elif item.suffix.lower()==".avro":
            raise ValueError(f"File has .avro suffix but is not an Avro object-container file: {item}")
    if not files:
        raise ValueError(f"No Avro object-container files found in {path}")
    return files


def _get_field(row, field):
    """Read a top-level or dot-separated nested field from an Avro record."""
    if field in row:
        return row[field]
    value=row
    for part in field.split("."):
        if isinstance(value, dict):
            if part not in value:
                return None
            value=value[part]
        elif isinstance(value, (list, tuple)) and part.isdigit():
            index=int(part)
            if index>=len(value):
                return None
            value=value[index]
        else:
            return None
    return value


def iter_records(path, file_format=None):
    path=Path(path)
    fmt=(file_format or ("avro" if path.is_dir() else path.suffix.lstrip("."))).lower()
    if fmt=="avro":
        try:
            from fastavro import reader
        except ImportError as exc:
            raise RuntimeError("Avro requires pip install fastavro") from exc
        for item in _avro_files(path):
            with item.open("rb") as f:
                for row in reader(f):
                    yield dict(row)
        return
    if path.is_dir():
        suffix={"jsonl":".jsonl","ndjson":".ndjson"}.get(fmt,"."+fmt)
        files=sorted(path.rglob("*"+suffix))
        if not files: raise ValueError(f"No {fmt} files found in {path}")
        for item in files:
            yield from iter_records(item,fmt)
        return
    if fmt=="csv":
        with path.open(encoding="utf-8-sig",newline="") as f:
            yield from csv.DictReader(f)
        return
    if fmt in {"jsonl","ndjson"}:
        with path.open(encoding="utf-8") as f:
            for n,line in enumerate(f,1):
                if line.strip():
                    row=json.loads(line)
                    if not isinstance(row,dict): raise ValueError(f"JSONL line {n} must be an object")
                    yield row
        return
    if fmt=="json":
        value=json.loads(path.read_text(encoding="utf-8"))
        if isinstance(value,dict): value=value.get("records",value.get("data"))
        if not isinstance(value,list): raise ValueError("JSON must be a list or contain records/data list")
        yield from value
        return
    raise ValueError(f"Unsupported input format: {fmt}")

def _sha256(path):
    h=hashlib.sha256()
    path=Path(path)
    files=sorted(p for p in path.rglob("*") if p.is_file()) if path.is_dir() else [path]
    for item in files:
        if path.is_dir(): h.update(str(item.relative_to(path)).encode("utf-8"))
        with item.open("rb") as f:
            for chunk in iter(lambda:f.read(1024*1024),b""): h.update(chunk)
    return h.hexdigest()

def build_connectome_streaming(records, metadata, output_dir, *, pre_field, post_field,
                                polarity_field=None, synapse_id_field=None,
                                weight_field=None, polarity_mapping=None,
                                atlas_mapping=None, input_path=None,
                                export_sparse=False, batch_size=10000):
    metadata.validate()
    out=Path(output_dir); out.mkdir(parents=True,exist_ok=True)
    db_path=out/"connectome.sqlite"
    if db_path.exists(): db_path.unlink()
    db=sqlite3.connect(str(db_path))
    db.execute("PRAGMA journal_mode=WAL")
    db.execute("PRAGMA synchronous=NORMAL")
    db.execute("CREATE TABLE nodes(node_id TEXT PRIMARY KEY)")
    db.execute("""CREATE TABLE edges(
        pre_id TEXT NOT NULL, post_id TEXT NOT NULL, polarity TEXT NOT NULL,
        weight_sum REAL NOT NULL, synapse_count INTEGER NOT NULL,
        PRIMARY KEY(pre_id,post_id,polarity))""")
    db.execute("CREATE TABLE synapse_ids(synapse_id TEXT PRIMARY KEY)")
    batch=[]; node_batch=set(); total=0; polarity_counts={"excitatory":0,"inhibitory":0,"unknown":0}
    try:
        for n,row in enumerate(records,1):
            pre=_get_field(row,pre_field); post=_get_field(row,post_field)
            if pre is None or post is None: raise ValueError(f"Record {n}: missing pre/post IDs")
            pre,post=str(pre),str(post)
            sid_value=_get_field(row,synapse_id_field) if synapse_id_field else None
            if synapse_id_field and sid_value is None:
                raise ValueError(f"Record {n}: missing synapse ID field {synapse_id_field!r}")
            sid=str(sid_value) if synapse_id_field else f"row:{n}"
            if synapse_id_field:
                try: db.execute("INSERT INTO synapse_ids VALUES (?)",(sid,))
                except sqlite3.IntegrityError as exc: raise ValueError(f"Duplicate synapse identifier: {sid}") from exc
            raw=_get_field(row,polarity_field) if polarity_field else None
            key=str(raw if raw is not None else "unknown").strip().lower()
            if polarity_mapping and key in polarity_mapping: key=str(polarity_mapping[key]).strip().lower()
            if key not in _POLARITY: raise ValueError(f"Unknown polarity {raw!r}; supply an explicit mapping")
            polarity=_POLARITY[key]
            raw_weight=_get_field(row,weight_field) if weight_field else 1.0
            try: weight=float(raw_weight)
            except (TypeError,ValueError) as exc: raise ValueError(f"Record {n}: invalid weight") from exc
            if not math.isfinite(weight) or weight<=0: raise ValueError(f"Record {n}: weight must be finite and positive")
            node_batch.add((pre,)); node_batch.add((post,))
            batch.append((pre,post,polarity,weight))
            polarity_counts[polarity]+=1; total+=1
            if len(batch)>=batch_size:
                db.executemany("INSERT OR IGNORE INTO nodes VALUES (?)",node_batch)
                db.executemany("""INSERT INTO edges VALUES (?,?,?,?,1)
                    ON CONFLICT(pre_id,post_id,polarity) DO UPDATE SET
                    weight_sum=weight_sum+excluded.weight_sum,
                    synapse_count=synapse_count+1""",batch)
                db.commit(); batch=[]; node_batch=set()
        if batch:
            db.executemany("INSERT OR IGNORE INTO nodes VALUES (?)",node_batch)
            db.executemany("""INSERT INTO edges VALUES (?,?,?,?,1)
                ON CONFLICT(pre_id,post_id,polarity) DO UPDATE SET
                weight_sum=weight_sum+excluded.weight_sum,
                synapse_count=synapse_count+1""",batch)
        db.commit()
        if total==0: raise ValueError("No synapse records were imported")

        node_ids=[r[0] for r in db.execute("SELECT node_id FROM nodes ORDER BY node_id")]
        node_index={node:i for i,node in enumerate(node_ids)}
        fields=["node_id","dataset_id","species","atlas_id","region_id","region_name","hemisphere","layer","mapping_method","confidence"]
        with (out/"nodes.csv").open("w",encoding="utf-8",newline="") as f:
            w=csv.DictWriter(f,fieldnames=fields); w.writeheader()
            for node in node_ids:
                m=(atlas_mapping or {}).get(node,{})
                w.writerow({"node_id":node,"dataset_id":metadata.dataset_id,"species":metadata.species,
                    **{k:m.get(k,"") for k in fields[3:]}})
        edge_fields=["pre_id","post_id","excitatory_weight","inhibitory_weight","unknown_weight","net_signed_weight","synapse_count"]
        query="""SELECT pre_id,post_id,
          SUM(CASE WHEN polarity='excitatory' THEN weight_sum ELSE 0 END),
          SUM(CASE WHEN polarity='inhibitory' THEN weight_sum ELSE 0 END),
          SUM(CASE WHEN polarity='unknown' THEN weight_sum ELSE 0 END),
          SUM(synapse_count)
          FROM edges GROUP BY pre_id,post_id ORDER BY pre_id,post_id"""
        pair_count=0
        with (out/"edges.csv").open("w",encoding="utf-8",newline="") as f:
            w=csv.DictWriter(f,fieldnames=edge_fields); w.writeheader()
            for pre,post,e,i,u,count in db.execute(query):
                w.writerow({"pre_id":pre,"post_id":post,"excitatory_weight":e,
                    "inhibitory_weight":i,"unknown_weight":u,"net_signed_weight":e-i,
                    "synapse_count":count})
                pair_count+=1
        (out/"node_index.json").write_text(json.dumps(node_index),encoding="utf-8")

        if export_sparse:
            try:
                import numpy as np
                from scipy.sparse import coo_matrix,save_npz
            except ImportError as exc: raise RuntimeError("Sparse export requires numpy and scipy") from exc
            for polarity,filename in (("excitatory","excitatory.npz"),("inhibitory","inhibitory.npz"),("unknown","unknown_polarity.npz")):
                rows=[]; cols=[]; vals=[]
                for pre,post,value in db.execute("SELECT pre_id,post_id,weight_sum FROM edges WHERE polarity=?",(polarity,)):
                    rows.append(node_index[pre]); cols.append(node_index[post]); vals.append(value)
                matrix=coo_matrix((np.asarray(vals,dtype=np.float32),(rows,cols)),shape=(len(node_ids),len(node_ids))).tocsr()
                save_npz(out/filename,matrix)

        manifest={"schema_version":"1.0","metadata":metadata.__dict__,
          "input_sha256":_sha256(input_path) if input_path else None,
          "counts":{"nodes":len(node_ids),"unique_directed_pairs":pair_count,"synapse_records":total,
            "excitatory_records":polarity_counts["excitatory"],
            "inhibitory_records":polarity_counts["inhibitory"],
            "unknown_polarity_records":polarity_counts["unknown"]},
          "atlas_mapped_nodes":sum(n in (atlas_mapping or {}) for n in node_ids),
          "storage":"SQLite aggregate graph; CSV exports",
          "sparse_matrices_exported":bool(export_sparse),
          "limitations":["H01 is a small tissue sample, not a whole-brain connectome.",
            "Automated segmentation and synapse annotations may contain errors.",
            "Unknown polarity is retained, never inferred.",
            "Atlas mapping requires an explicit verified mapping table.",
            "EM connectivity alone does not establish functional activity."]}
        (out/"manifest.json").write_text(json.dumps(manifest,indent=2),encoding="utf-8")
        return manifest
    finally:
        db.close()
