"""Metadata-only prospective selection for DANDI 001625 human Patch-seq.

No NWB or sequence download. The output manifest must be committed as an
immutable source pin before a separate future raw/model experiment.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import re
from urllib.parse import urlsplit,parse_qs

from .acquire import API,HUMAN_SPECIES_ID,_is_open,_read_json,_require

DATASET="001625"
SEED="20261223-human-patchseq-001625-prospective"
LICENSE="spdx:CC-BY-4.0"
MAX_ASSET_BYTES=80_000_000
MAX_TOTAL_BYTES=240_000_000
MAX_FILES=500
MAX_ASSETS=6


def select_assets(rows):
    groups={}
    for r in rows:
        path,size=r["path"],r["size"]
        if not path.endswith(".nwb") or type(size) is not int or not 0<size<=MAX_ASSET_BYTES:
            continue
        group=path.split("/",1)[0]
        _require(group.startswith("sub-") and "/" in path,"invalid subject-path group")
        groups.setdefault(group,[]).append(r)
    selected=[]
    for g in sorted(groups,key=lambda g:hashlib.sha256(f"{SEED}:{g}".encode()).hexdigest()):
        r=min(groups[g],key=lambda x:(x["size"],x["path"]))
        if sum(x["size"] for x in selected)+r["size"]<=MAX_TOTAL_BYTES:
            selected.append(r)
        if len(selected)>=MAX_ASSETS:
            break
    _require(3<=len(selected)<=MAX_ASSETS,"insufficient bounded metadata-only subject groups")
    return selected


def validate_next(url,root,page):
    p=urlsplit(url)
    expected=urlsplit(root+"/assets/")
    _require((p.scheme,p.netloc,p.path)==(expected.scheme,expected.netloc,expected.path)
             and not p.fragment and parse_qs(p.query)=={"page":[str(page)],"page_size":["100"]},
             "unexpected asset pagination")


def discover():
    dataset=_read_json(f"{API}/dandisets/{DATASET}/")
    ident=dataset.get("identifier")
    _require(ident in (DATASET,"DANDI:"+DATASET),"wrong dataset identity")
    recent=dataset.get("most_recent_published_version")
    _require(isinstance(recent,dict) and isinstance(recent.get("version"),str)
             and re.fullmatch(r"0\.\d+\.\d+",recent["version"]),"no validated published version")
    version=recent["version"]
    root=f"{API}/dandisets/{DATASET}/versions/{version}"
    metadata=_read_json(root+"/")
    doi=f"10.48324/dandi.{DATASET}/{version}"
    _require(metadata.get("identifier")=="DANDI:"+DATASET and metadata.get("version")==version
             and metadata.get("doi")==doi and metadata.get("publishedBy")
             and _is_open(metadata) and metadata.get("license")==[LICENSE],
             "release identity, publication, access or license mismatch")
    summary=metadata["assetsSummary"]
    files,subjects=summary["numberOfFiles"],summary["numberOfSubjects"]
    _require({x.get("identifier") for x in summary["species"]}=={HUMAN_SPECIES_ID}
             and type(files) is int and 0<files<=MAX_FILES
             and type(subjects) is int and subjects>=3,"release summary outside expected scope")
    rows=[]
    pages=(files+99)//100
    for n in range(1,pages+1):
        page=_read_json(root+f"/assets/?page={n}&page_size=100")
        _require(page.get("count")==files if n==1 else page.get("count") in (None,files),
                 "release count differs")
        _require(len(page["results"])==min(100,files-100*(n-1)),"incomplete asset page")
        if n<pages:
            validate_next(page["next"],root,n+1)
        else:
            _require(page.get("next") is None,"extra uninspected pages")
        rows.extend(page["results"])
    _require(len({r["asset_id"] for r in rows})==files and len({r["path"] for r in rows})==files,
             "duplicate release inventory")
    pins=[]
    for r in select_assets(rows):
        aid=r["asset_id"]
        _require(re.fullmatch(r"[0-9a-f]{8}-(?:[0-9a-f]{4}-){3}[0-9a-f]{12}",aid),"invalid asset identity")
        meta=_read_json(f"{API}/assets/{aid}/")
        digest=meta.get("digest",{}).get("dandi:sha2-256")
        _require(_is_open(meta) and meta.get("contentSize")==r["size"]
                 and meta.get("encodingFormat")=="application/x-nwb"
                 and isinstance(digest,str) and re.fullmatch(r"[0-9a-f]{64}",digest),
                 "asset metadata / SHA-256 mismatch")
        pins.append({"asset_id":aid,"bytes":r["size"],"sha256":digest})
    return {"dataset_id":DATASET,"version":version,"doi":doi,"license":LICENSE,
            "selection_seed":SEED,"max_asset_bytes":MAX_ASSET_BYTES,"max_total_bytes":MAX_TOTAL_BYTES,
            "source_files":files,"source_subject_groups":subjects,"selected_groups":len(pins),
            "planned_bytes":sum(x["bytes"] for x in pins),"assets":pins,
            "raw_bytes_downloaded":0,"role":"metadata_only_prospective_cohort_no_trace_inspection",
            "limitations":["Distinct source path groups; cross-release donor identity not established.",
                           "Only public NWB metadata; no sequence data or patient-level information."]}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output",type=Path,required=True)
    a=p.parse_args()
    result=discover()
    a.output.parent.mkdir(parents=True,exist_ok=True)
    a.output.write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")
    print(json.dumps(result,indent=2,allow_nan=False))


if __name__=="__main__":
    main()
