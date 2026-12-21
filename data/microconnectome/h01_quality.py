"""Read-only, streaming quality audit for an imported H01 C3 graph."""
from __future__ import annotations
import argparse, csv, json, math, sqlite3
from collections import Counter
from pathlib import Path

BINS=((0,.5,"[0,.5)"),(.5,.7,"[.5,.7)"),(.7,.8,"[.7,.8)"),(.8,.9,"[.8,.9)"),(.9,.95,"[.9,.95)"),(.95,1,"[.95,1]"))

def _num(value):
    if value is None or str(value).strip()=="": return None
    try: n=float(value)
    except (TypeError,ValueError): return None
    return n if math.isfinite(n) else None

def audit_h01_connectome(input_dir, *, output_path=None):
    root=Path(input_dir); dbp=root/"connectome.sqlite"; csvp=root/"synapse_annotations.csv"
    if not dbp.is_file(): raise FileNotFoundError(f"Missing canonical graph database: {dbp}")
    if not csvp.is_file(): raise FileNotFoundError(f"Missing annotation sidecar: {csvp}")
    db=sqlite3.connect(f"file:{dbp.resolve()}?mode=ro",uri=True)
    try:
        tables={r[0] for r in db.execute("SELECT name FROM sqlite_master WHERE type='table'")}
        if not {"nodes","edges"}.issubset(tables): raise ValueError("connectome.sqlite must contain nodes and edges tables")
        nodes=db.execute("SELECT COUNT(*) FROM nodes").fetchone()[0]
        edge_rows=db.execute("SELECT COUNT(*) FROM edges").fetchone()[0]
        pairs=db.execute("SELECT COUNT(*) FROM (SELECT pre_id,post_id FROM edges GROUP BY pre_id,post_id)").fetchone()[0]
        synapses=int(db.execute("SELECT COALESCE(SUM(synapse_count),0) FROM edges").fetchone()[0])
        self_edges=db.execute("SELECT COUNT(*) FROM edges WHERE pre_id=post_id").fetchone()[0]
        self_synapses=int(db.execute("SELECT COALESCE(SUM(synapse_count),0) FROM edges WHERE pre_id=post_id").fetchone()[0])
        polarity={r[0]:int(r[1]) for r in db.execute("SELECT polarity,SUM(synapse_count) FROM edges GROUP BY polarity")}
        indeg=db.execute("SELECT COUNT(*),MIN(degree),MAX(degree) FROM (SELECT post_id,SUM(synapse_count) AS degree FROM edges GROUP BY post_id)").fetchone()
        outdeg=db.execute("SELECT COUNT(*),MIN(degree),MAX(degree) FROM (SELECT pre_id,SUM(synapse_count) AS degree FROM edges GROUP BY pre_id)").fetchone()
    finally: db.close()
    required={"synapse_key","pre_id","post_id"}
    types=Counter(); hist={b[2]:0 for b in BINS}
    count=miss_pre=miss_post=miss_key=self_loops=coord_partial=coord_invalid=conf_invalid=conf_n=0
    conf_sum=0.; conf_min=conf_max=None; cmin=[None]*3; cmax=[None]*3
    with csvp.open(encoding="utf-8",newline="") as f:
        reader=csv.DictReader(f)
        if not required.issubset(set(reader.fieldnames or [])): raise ValueError(f"Annotation CSV must include columns: {sorted(required)}")
        for row in reader:
            count+=1; pre=(row.get("pre_id") or "").strip(); post=(row.get("post_id") or "").strip()
            miss_pre+=not bool(pre); miss_post+=not bool(post); miss_key+=not bool((row.get("synapse_key") or "").strip())
            self_loops+=bool(pre and post and pre==post)
            typ=row.get("source_synapse_type"); types["<missing>" if typ in (None,"") else str(typ)]+=1
            c=_num(row.get("source_confidence"))
            if c is None or not 0<=c<=1: conf_invalid+=1
            else:
                conf_n+=1; conf_sum+=c; conf_min=c if conf_min is None else min(conf_min,c); conf_max=c if conf_max is None else max(conf_max,c)
                for lo,hi,label in BINS:
                    if lo<=c<hi or (hi==1 and c==1): hist[label]+=1; break
            coords=[_num(row.get("location_"+axis)) for axis in "xyz"]
            if any(v is None for v in coords): coord_partial+=1
            if any(v is not None and not math.isfinite(v) for v in coords): coord_invalid+=1
            for i,v in enumerate(coords):
                if v is not None: cmin[i]=v if cmin[i] is None else min(cmin[i],v); cmax[i]=v if cmax[i] is None else max(cmax[i],v)
    report={
      "schema_version":"1.0","dataset_id":"h01-c3-human-cortex","input_directory":str(root),
      "counts":{"synapse_annotation_records":count,"graph_nodes":nodes,"graph_edge_rows_by_polarity":edge_rows,"unique_directed_neuron_pairs":pairs,"graph_synapse_count":synapses,"polarity_synapse_counts":polarity},
      "integrity":{"missing_pre_ids":int(miss_pre),"missing_post_ids":int(miss_post),"missing_synthetic_synapse_keys":int(miss_key),"self_loop_annotation_records":int(self_loops),"self_loop_edge_rows":self_edges,"self_loop_graph_synapses":self_synapses,"annotation_graph_count_delta":count-synapses},
      "confidence":{"valid_count":conf_n,"invalid_or_missing_count":conf_invalid,"mean":conf_sum/conf_n if conf_n else None,"min":conf_min,"max":conf_max,"histogram":hist},
      "coordinates":{"missing_or_partial_records":coord_partial,"invalid_records":coord_invalid,"min":dict(zip("xyz",cmin)),"max":dict(zip("xyz",cmax)),"units":"source units; not converted or atlas-registered"},
      "source_synapse_type_counts":dict(sorted(types.items())),
      "degree":{"in_degree_neurons":indeg[0],"out_degree_neurons":outdeg[0],"in_degree_min":indeg[1],"in_degree_max":indeg[2],"out_degree_min":outdeg[1],"out_degree_max":outdeg[2]},
      "scientific_limitations":["H01 C3 is an approximately 1 mm3 human tissue sample, not a whole-brain connectome.","Source synapse type is counted but not interpreted as excitatory or inhibitory.","Confidence is a source annotation, not a calibrated probability unless defined as such by the source.","Coordinates remain in source units; no atlas registration or physical-unit conversion is inferred.","Self-loops and repeated neuron pairs are reported, not automatically removed.","EM connectivity does not establish functional activity."]}
    target=Path(output_path) if output_path else root/"quality_report.json"; target.parent.mkdir(parents=True,exist_ok=True)
    target.write_text(json.dumps(report,indent=2,sort_keys=True),encoding="utf-8"); report["report_path"]=str(target)
    return report

def main(argv=None):
    p=argparse.ArgumentParser(description="Audit an imported H01 C3 connectome.")
    p.add_argument("--input",required=True,help="Directory produced by h01_cli"); p.add_argument("--output",help="Optional JSON report path")
    a=p.parse_args(argv); print(json.dumps(audit_h01_connectome(a.input,output_path=a.output),indent=2)); return 0
if __name__=="__main__": raise SystemExit(main())
