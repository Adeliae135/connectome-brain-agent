"""Research-only aggregate QC of a pinned Allen synaptic physiology database."""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
import sqlite3
import tempfile
import time
from urllib.request import Request,build_opener

import numpy as np

from . import discover_database as discovery
from data.empirical.human_patchseq.acquire import _require

MANIFEST=Path(__file__).with_name("database_manifest.json")
MAX_BYTES=240_000_000
MAX_ROWS=100_000
SPECIES=("human","mouse")
TYPES=("ex","in")
MIN_SUMMARY=5
SYN_METRICS=("latency","psp_amplitude","psp_rise_time","psp_decay_tau","psc_amplitude","psc_rise_time","psc_decay_tau")
DYN_METRICS=("n_source_events","paired_pulse_ratio_50hz","stp_initial_50hz","stp_induction_50hz","stp_recovery_250ms")
TABLES={
    "slice":{"id","species"},
    "experiment":{"id","slice_id"},
    "pair":{"id","experiment_id","has_synapse","has_electrical","n_ex_test_spikes","n_in_test_spikes"},
    "synapse":{"pair_id","synapse_type",*SYN_METRICS},
    "dynamics":{"pair_id","qc_pass",*DYN_METRICS},
}
POSITIVE={"latency","psp_rise_time","psp_decay_tau","psc_rise_time","psc_decay_tau","n_source_events"}


def resolve_pin():
    reference=json.loads(MANIFEST.read_text(encoding="utf-8"))
    _require(reference["status"]=="metadata_pin_ready" and reference["database_bytes_downloaded"]==0
             and discovery.discover()==reference,"published DB metadata differs from frozen manifest")
    pin=reference["selected_database"]
    _require(pin["key"]=="synphys_r2.1_small.sqlite" and pin["schema_version"]=="22"
             and pin["bytes"]==176771072 and 0<pin["bytes"]<=MAX_BYTES,"unexpected frozen DB scope")
    return pin


def acquire(pin,directory):
    path=directory/"synphys.sqlite"
    request=Request(discovery.safe_url(pin["url"],discovery.HOST),
                    headers={"If-Match":pin["etag"],"Accept-Encoding":"identity"})
    count=0
    digest=hashlib.sha256()
    with build_opener(discovery.SameHost(discovery.HOST)).open(request,timeout=60) as response:
        _require(response.geturl()==pin["url"] and response.status==200
                 and response.headers.get("Content-Length")==str(pin["bytes"])
                 and response.headers.get("ETag")==pin["etag"]
                 and response.headers.get("Last-Modified")==pin["last_modified"]
                 and response.headers.get("Content-Encoding","identity")=="identity",
                 "object response differs from frozen metadata")
        with path.open("xb") as out:
            while True:
                chunk=response.read(1024*1024)
                if not chunk:
                    break
                count+=len(chunk)
                _require(count<=pin["bytes"]<=MAX_BYTES,"database download exceeds bound")
                digest.update(chunk)
                out.write(chunk)
    _require(count==pin["bytes"] and path.stat().st_size==count,"database byte count differs")
    second=hashlib.sha256()
    with path.open("rb") as inp:
        _require(inp.read(16)==b"SQLite format 3\x00","file is not SQLite")
        inp.seek(0)
        for chunk in iter(lambda:inp.read(1024*1024),b""):
            second.update(chunk)
    _require(second.hexdigest()==digest.hexdigest(),"disk round-trip checksum differs")
    return path,digest.hexdigest()


def schema_check(db):
    report={}
    for table,columns in TABLES.items():
        rows=db.execute("SELECT type, sql FROM sqlite_master WHERE name=?",(table,)).fetchall()
        if len(rows)!=1 or rows[0][0]!="table" or not isinstance(rows[0][1],str) or not rows[0][1].upper().lstrip().startswith("CREATE TABLE"):
            report[table]={"status":"missing_or_nonordinary_table"}
            continue
        present={r[1] for r in db.execute(f"PRAGMA table_info({table})")}
        missing=sorted(columns-present)
        report[table]={"status":"ready" if not missing else "missing_allowlisted_columns",
                       "missing_required_columns":missing}
    return report


def authorizer(action,table,column,database,trigger):
    if action==sqlite3.SQLITE_SELECT:
        return sqlite3.SQLITE_OK
    if action==sqlite3.SQLITE_READ and database=="main" and trigger is None and table in TABLES and (column in TABLES[table] or column==""):
        return sqlite3.SQLITE_OK
    if action==sqlite3.SQLITE_FUNCTION and column and column.lower()=="count":
        return sqlite3.SQLITE_OK
    return sqlite3.SQLITE_DENY


def bounded_rows(db,sql,params=()):
    rows=db.execute(sql,params).fetchmany(MAX_ROWS+1)
    _require(len(rows)<=MAX_ROWS,"aggregate input row cap exceeded")
    return rows


def metric_summary(values,positive=False):
    finite=[]
    missing=invalid=0
    for v in values:
        if v is None:
            missing+=1
        elif type(v) not in (int,float) or not math.isfinite(v) or (positive and v<=0):
            invalid+=1
        else:
            finite.append(float(v))
    out={"records":len(values),"valid":len(finite),"missing":missing,"invalid":invalid,
         "zero_count":sum(v==0 for v in finite),"negative_count":sum(v<0 for v in finite),
         "median":None,"q25":None,"q75":None}
    if len(finite)>=MIN_SUMMARY:
        q=np.quantile(np.array(finite,dtype=np.float64),[.25,.5,.75])
        _require(np.isfinite(q).all(),"nonfinite aggregate quantile")
        out.update({"q25":float(q[0]),"median":float(q[1]),"q75":float(q[2])})
    return out


def aggregate(db,schema):
    if any(schema[k]["status"]!="ready" for k in ("slice","experiment","pair","synapse")):
        return {"status":"required_schema_unavailable","species":{}}
    db.set_authorizer(authorizer)
    totals={}
    joined=" FROM pair p JOIN experiment e ON p.experiment_id=e.id JOIN slice sl ON e.slice_id=sl.id "
    known_total=0
    for sp in SPECIES:
        clause=joined+"WHERE sl.species=?"
        # Count all pairs in SQL; never materialize the potentially large pair inventory.
        pair_count=db.execute("SELECT COUNT(p.id)"+clause,(sp,)).fetchone()[0]
        known_total+=pair_count
        def calls(column):
            _require(column in {"has_synapse","has_electrical"},"invalid manual call field")
            groups=bounded_rows(db,f"SELECT p.{column},COUNT(p.id)"+clause+f" GROUP BY p.{column}",(sp,))
            counts=Counter()
            for value,n in groups:
                status="missing" if value is None else "positive" if value==1 else "negative" if value==0 else "invalid"
                counts[status]+=n
            _require(sum(counts.values())==pair_count,"manual call count differs")
            return {k:counts[k] for k in ("positive","negative","missing","invalid")}
        def coverage(column):
            _require(column in {"n_ex_test_spikes","n_in_test_spikes"},"invalid test spike field")
            groups=bounded_rows(db,f"SELECT p.{column},COUNT(p.id)"+clause+f" GROUP BY p.{column}",(sp,))
            result={"zero":0,"positive":0,"missing":0,"invalid":0}
            for v,n in groups:
                k="missing" if v is None else ("zero" if v==0 else "positive" if v>0 else "invalid") if type(v) is int else "invalid"
                result[k]+=n
            _require(sum(result.values())==pair_count,"test spike coverage differs")
            return result
        base={"ordered_pair_records":pair_count,"manual_chemical_calls":calls("has_synapse"),
              "manual_electrical_calls":calls("has_electrical"),
              "exc_test_spike_coverage":coverage("n_ex_test_spikes"),
              "inh_test_spike_coverage":coverage("n_in_test_spikes")}
        syn_join=joined+"JOIN synapse s ON s.pair_id=p.id "
        where="WHERE sl.species=? AND p.has_synapse=1"
        joined_count,distinct_count=db.execute("SELECT COUNT(*),COUNT(DISTINCT p.id)"+syn_join+where,(sp,)).fetchone()
        _require(joined_count==distinct_count,"duplicate synapse rows for same confirmed pair")
        syns=bounded_rows(db,"SELECT s.synapse_type,"+",".join("s."+k for k in SYN_METRICS)+syn_join+where,(sp,))
        base["confirmed_with_synapse_records"]=len(syns)
        base["other_or_missing_synapse_type"]=sum(row[0] not in TYPES for row in syns)
        base["synaptic_metrics"]={}
        for kind in TYPES:
            group=[r for r in syns if r[0]==kind]
            base["synaptic_metrics"][kind]={"records":len(group),**{
                metric:metric_summary([r[i+1] for r in group],metric in POSITIVE)
                for i,metric in enumerate(SYN_METRICS)}}
        base["dynamics_status"]=schema["dynamics"]["status"]
        if schema["dynamics"]["status"]=="ready":
            dj=syn_join+"JOIN dynamics d ON d.pair_id=p.id "
            count,distinct=db.execute("SELECT COUNT(*),COUNT(DISTINCT p.id)"+dj+where,(sp,)).fetchone()
            _require(count==distinct,"duplicate dynamics rows")
            dyn=bounded_rows(db,"SELECT s.synapse_type,d.qc_pass,"+",".join("d."+k for k in DYN_METRICS)+dj+where,(sp,))
            base["dynamics_records"]=len(dyn)
            base["dynamics_qc_pass"]=sum(r[1]==1 for r in dyn)
            base["dynamics_qc_fail_or_missing"]=len(dyn)-base["dynamics_qc_pass"]
            base["dynamics_metrics"]={}
            for kind in TYPES:
                group=[r for r in dyn if r[0]==kind and r[1]==1]
                base["dynamics_metrics"][kind]={"qc_pass_records":len(group),**{
                    k:metric_summary([r[i+2] for r in group],k in POSITIVE)
                    for i,k in enumerate(DYN_METRICS)}}
        totals[sp]=base
    # Explicitly reference an allowlisted non-rowid column, avoiding SQLite
    # count-only shortcut on an INTEGER PRIMARY KEY or unrelated index.
    inventory=bounded_rows(db,"SELECT p.experiment_id IS NULL,COUNT(p.id) FROM pair p NOT INDEXED GROUP BY p.experiment_id IS NULL")
    all_pairs=sum(n for _,n in inventory)
    _require(known_total<=all_pairs,"pair inventory or species joins differ")
    return {"status":"aggregate_verified","all_pair_records":all_pairs,
            "pair_records_outside_human_mouse_join":all_pairs-known_total,"species":totals}


def inspect_file(path):
    db=sqlite3.connect(path.resolve().as_uri()+"?mode=ro&immutable=1",uri=True)
    try:
        db.enable_load_extension(False)
        db.execute("PRAGMA trusted_schema=OFF")
        db.execute("PRAGMA query_only=ON")
        deadline=time.monotonic()+100.
        db.set_progress_handler(lambda: int(time.monotonic()>deadline),10000)
        check=db.execute("PRAGMA quick_check(1)").fetchone()
        _require(check==("ok",),"SQLite quick_check failed")
        schema=schema_check(db)
        result=aggregate(db,schema)
        return {"sqlite_quick_check":"ok","schema":schema,"aggregates":result}
    finally:
        db.close()


def run(directory):
    pin=resolve_pin()
    path,sha=acquire(pin,directory)
    results=inspect_file(path)
    return {"source":"Allen Institute Synaptic Physiology","release_version":pin["release_version"],
            "declared_schema_version":pin["schema_version"],"database_key":pin["key"],
            "verified_transfer_bytes":pin["bytes"],"provider_etag":pin["etag"],
            "database_sha256":sha,"disk_roundtrip_sha256_verified":True,
            "license_scope":"noncommercial research only; Allen Institute Terms of Use",
            **results,"model_promotion":False,"limitations":[
                "Complete selected derived database file, not original raw recordings or whole connectomes.",
                "Human and mouse separately; manual connection labels include unobserved/unknown calls, not a probability of connection.",
                "Aggregate scalar measurements only; no patient/demographic fields, IDs, coordinates, raw traces, BLOBs or pickle loading.",
                "Units according to provider schema: PSP volts, PSC amperes, time seconds, ratios dimensionless.",
                "Short-term dynamics summaries are descriptive, not long-term plasticity or calibrated model parameters.",
            ]}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",type=Path,required=True)
    args=parser.parse_args()
    with tempfile.TemporaryDirectory(prefix="allen-synphys-") as tmp:
        report=run(Path(tmp))
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(report,indent=2,allow_nan=False)+"\n",encoding="utf-8")
    print(json.dumps(report,indent=2,allow_nan=False))


if __name__=="__main__":
    main()
