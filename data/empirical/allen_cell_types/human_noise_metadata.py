"""Bounded, metadata-only Allen human frozen-noise sweep coverage."""
from __future__ import annotations
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import urllib.error
from urllib.parse import urlencode,urlsplit
from urllib.request import Request,build_opener,HTTPRedirectHandler

from .discover import retry_transient_call

HOST="api.brain-map.org"
API=f"https://{HOST}/api/v2/data/query.json"
MAX_BODY=2_000_000
MAX_INVENTORY=2000
MAX_SCREEN=32
MAX_PINS=4
SEED="20261224-human-noise-metadata"
SPEC_FIELDS=("specimen__id","donor__species","structure__layer","structure_parent__acronym")
SWEEP_FIELDS=("specimen_id","sweep_number","stimulus_name","stimulus_units","workflow_state")
QC={"passed","auto_passed","manual_passed"}
NOISE=("Noise 1","Noise 2")
CURRENT={"amps","amp","a","pa","picoamps"}


class SameHost(HTTPRedirectHandler):
    def redirect_request(self,req,fp,code,msg,headers,newurl):
        p=urlsplit(newurl)
        if p.scheme!="https" or p.hostname!=HOST or p.port not in (None,443) or p.username or p.password:
            raise ValueError("unexpected metadata redirect")
        return super().redirect_request(req,fp,code,msg,headers,newurl)


def query(model,criteria,fields,limit):
    # Use official RMA column selection; no demographics, donor ID, clinical info or coordinates.
    allowed={"ApiCellTypesSpecimenDetail":SPEC_FIELDS,"EphysSweep":SWEEP_FIELDS}
    if model not in allowed or tuple(fields)!=allowed[model] or not 0<limit<=MAX_INVENTORY:
        raise ValueError("query scope not allowed")
    q=f"model::{model},rma::criteria,{criteria},rma::options[only$eq'{','.join(fields)}'][num_rows$eqall]"
    url=API+"?"+urlencode({"criteria":q})
    with build_opener(SameHost()).open(Request(url,headers={"Accept":"application/json"}),timeout=30) as response:
        if response.status!=200 or urlsplit(response.geturl()).hostname!=HOST:
            raise ValueError("unexpected metadata response")
        raw=response.read(MAX_BODY+1)
    if len(raw)>MAX_BODY: raise ValueError("metadata body exceeds bound")
    result=json.loads(raw)
    rows=result.get("msg")
    if result.get("success") is not True or not isinstance(rows,list) or len(rows)>limit:
        raise ValueError("metadata incomplete or over scope")
    if type(result.get("total_rows")) is not int or result["total_rows"]!=len(rows):
        raise ValueError("metadata row inventory incomplete")
    return [dict((k,row.get(k)) for k in fields) for row in rows]


def select_inventory(rows):
    cells=[]
    seen=set()
    for r in rows:
        aid=r["specimen__id"]
        species=r["donor__species"]
        if type(aid) is not int or aid<=0 or aid in seen or not isinstance(species,str) or species.casefold()!="homo sapiens":
            raise ValueError("invalid human specimen inventory")
        seen.add(aid)
        layer=r["structure__layer"]
        area=r["structure_parent__acronym"]
        if layer is not None and not isinstance(layer,str): raise ValueError("unknown layer schema")
        if area is not None and not isinstance(area,str): raise ValueError("unknown area schema")
        cells.append({"specimen_id":aid,"layer":layer,"area":area})
    l1=[c for c in cells if c["layer"]=="1"]
    def rank(c):
        return hashlib.sha256(f"{SEED}:{c['specimen_id']}".encode()).hexdigest()
    # Explicit L1 priority; non-L1 only separately labelled if remaining budget.
    ordered=sorted(l1,key=rank)+sorted([c for c in cells if c["layer"] not in (None,"","1")],key=rank)
    return cells,ordered[:MAX_SCREEN]


def summarize_sweeps(cell,rows):
    seen=set()
    noise={n:[] for n in NOISE}
    counts=Counter()
    for r in rows:
        n=r["sweep_number"]
        if r["specimen_id"]!=cell["specimen_id"] or type(n) is not int or n<0 or n in seen:
            raise ValueError("sweep inventory differs")
        seen.add(n)
        name=r["stimulus_name"]
        if name not in NOISE:
            continue
        state=r["workflow_state"]
        units=r["stimulus_units"]
        good=isinstance(state,str) and state.casefold() in QC and isinstance(units,str) and units.casefold() in CURRENT
        status="accepted_metadata" if good else "qc_or_units_unverified"
        counts[name+":"+status]+=1
        noise[name].append({"sweep_number":n,"qc_state":state if isinstance(state,str) and len(state)<40 else None,
                            "units":units if isinstance(units,str) and len(units)<20 else None,"status":status})
    valid={k:sum(x["status"]=="accepted_metadata" for x in v) for k,v in noise.items()}
    return {**cell,"status":"eligible_repeat_metadata" if min(valid.values())>=2 else "insufficient_repeat_metadata",
            "total_sweeps":len(rows),"noise_sweeps":noise,"accepted_counts":valid,
            "noise_status_counts":dict(counts)}


def discover():
    human_criteria="[donor__species$il'homo sapiens']"
    try:
        rows=retry_transient_call(lambda:query("ApiCellTypesSpecimenDetail",human_criteria,SPEC_FIELDS,MAX_INVENTORY),retry_attempts=2)
    except (urllib.error.HTTPError,urllib.error.URLError,TimeoutError,ValueError) as e:
        return {"status":"source_metadata_unavailable","failure_type":type(e).__name__,
                "http_status":getattr(e,"code",None),"selected":[],
                "raw_bytes_downloaded":0,"model_promotion":False}
    cells,selected=select_inventory(rows)
    screened=[]
    for cell in selected:
        aid=cell["specimen_id"]
        try:
            sweeps=retry_transient_call(lambda:query("EphysSweep",f"[specimen_id$eq{aid}]",SWEEP_FIELDS,1000),retry_attempts=2)
            screened.append(summarize_sweeps(cell,sweeps))
        except (urllib.error.HTTPError,urllib.error.URLError,TimeoutError,ValueError) as e:
            screened.append({**cell,"status":"sweep_metadata_unavailable","failure_type":type(e).__name__,
                             "http_status":getattr(e,"code",None)})
            if getattr(e,"code",None) in (403,429,503):
                # No repeated queries against an unavailable or restricted service.
                break
    complete=len(screened)==len(selected) and all(x["status"]!="sweep_metadata_unavailable" for x in screened)
    eligible=[c for c in screened if c["status"]=="eligible_repeat_metadata"]
    # Only pin candidate IDs; size, provenance, license and raw waveform gates remain separate.
    l1=[x for x in eligible if x["layer"]=="1"]
    other=[x for x in eligible if x["layer"]!="1"]
    pins=(l1+other)[:MAX_PINS] if complete else []
    if len(pins)<2: pins=[]
    return {"status":"candidate_metadata_ready" if len(pins)>=2 else "insufficient_or_incomplete_metadata",
            "provider":"Allen Institute Cell Types Database","license_scope":"noncommercial research only; verify exact release before raw access",
            "population_human_specimens":len(cells),"population_l1_specimens":sum(c["layer"]=="1" for c in cells),
            "screen_limit":MAX_SCREEN,"screened":len(screened),"screen_complete":complete,
            "screen_plan":[c["specimen_id"] for c in selected],"seed":SEED,
            "results":screened,"eligible_l1":len(l1),"eligible_non_l1":len(other),
            "selected":[{"specimen_id":x["specimen_id"],"layer":x["layer"],"area":x["area"],
                         "noise_sweeps":{key:sorted(y["sweep_number"] for y in val if y["status"]=="accepted_metadata")
                                         for key,val in x["noise_sweeps"].items()}} for x in pins],
            "raw_bytes_downloaded":0,"model_promotion":False,
            "limitations":["Separate sweeps by provider metadata, not within-block repetitions; actual waveform equivalence and QC not verified.",
                           "No donor identity/linkage or cross-release independent donor claim.",
                           "Metadata-only; no raw recording, file size/identity or source checksum checked here.",
                           "Prioritize L1; other known layers explicitly separate; no clinical/demographic metadata."]}


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--output",type=Path,required=True)
    a=p.parse_args()
    r=discover()
    a.output.parent.mkdir(parents=True,exist_ok=True)
    a.output.write_text(json.dumps(r,indent=2,allow_nan=False)+"\n")
    print(json.dumps(r,indent=2,allow_nan=False))

if __name__=="__main__":
    main()
