"""Predeclared zero-shot passive RC evaluation on untouched human donor groups.

No optimizer is invoked and no parameter is chosen using target responses.
The exact source report and frozen manifest were committed before any target
response was downloaded. Reports are observational research diagnostics.
"""
from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import re
import tempfile

from .acquire import (API, COHORT, MAX_ASSET_BYTES, MAX_TOTAL_BYTES, _read_json,
                      _require, acquire_asset, inspect_file, resolve_release, select_assets)
from .calibrate_passive import (DEFAULT, LOWER, UPPER, MAX_LEVEL_RMSE_MV,
                                MIN_LEVEL_IMPROVEMENT, read_cell, score)

INDEPENDENT = COHORT.with_name("independent_cohort.json")
SOURCE_REPORT = COHORT.with_name("exploratory_passive_report.json")
PARAM_FIELDS = ("capacitance_pF","leak_conductance_nS","resting_potential_mV")
MIN_LEVELS = 3


def _parameters(record):
    values=tuple(float(record[k]) for k in PARAM_FIELDS)
    _require(all(math.isfinite(x) and lo<=x<=hi for x,lo,hi in zip(values,LOWER,UPPER)),
             "invalid frozen estimate")
    return values


def validate_manifest(pilot, independent, source_report):
    for field in ("dataset_id","version","doi","license","max_asset_bytes","max_total_bytes"):
        _require(independent[field]==pilot[field],"independent release or budget mismatch")
    _require(independent["cohort_role"]=="independent_donor_groups_predeclared_before_response_acquisition"
             and independent["selection_seed"]=="20261223-human-independent-passive",
             "unexpected independent selection protocol")
    excluded=[a["asset_id"] for a in pilot["assets"]]
    _require(independent["excluded_exploratory_asset_ids"]==excluded,
             "independent cohort must exclude all exploratory assets and donors")
    assets=independent["assets"]
    _require(len(assets)==3 and len({a["asset_id"] for a in assets})==3
             and not set(excluded).intersection(a["asset_id"] for a in assets),
             "expected three disjoint pinned assets")
    for a in assets:
        _require(type(a["bytes"]) is int and 0<a["bytes"]<=MAX_ASSET_BYTES
                 and re.fullmatch(r"[0-9a-f]{8}-(?:[0-9a-f]{4}-){3}[0-9a-f]{12}",a["asset_id"])
                 and re.fullmatch(r"[0-9a-f]{64}",a["sha256"]), "invalid asset pin")
    _require(sum(a["bytes"] for a in assets)<=MAX_TOTAL_BYTES,"independent byte budget exceeded")
    _require(hashlib.sha256(source_report).hexdigest()==independent["source_exploratory_report_sha256"],
             "frozen source report hash mismatch")
    report=json.loads(source_report)
    _require(report["dataset_id"]=="DANDI:"+pilot["dataset_id"]
             and report["version"]==pilot["version"] and report["doi"]==pilot["doi"],
             "source report identity mismatch")
    passed={x["asset_id"]:x["fit"] for x in report["cells"] if x["status"]=="exploratory_criteria_pass"}
    estimates=independent["frozen_source_estimates"]
    _require(len(estimates)==2 and {x["asset_id"] for x in estimates}==set(passed)
             and set(passed).issubset(excluded),"source estimate provenance mismatch")
    source_params=[]
    for x in estimates:
        values=_parameters(x)
        _require(values==_parameters(passed[x["asset_id"]]),"source estimate differs from frozen report")
        source_params.append(values)
    mean=_parameters(independent["predeclared_transfer_candidate"])
    _require(mean==tuple(sum(v[i] for v in source_params)/len(source_params) for i in range(3)),
             "candidate differs from preregistered source mean")
    return {"engineering_default":DEFAULT,"frozen_source_1":source_params[0],
            "frozen_source_2":source_params[1],"frozen_mean":mean}


def validate_selection(rows, pilot, independent):
    source_ids={a["asset_id"] for a in pilot["assets"]}
    excluded_groups={a["path"].split("/",1)[0] for a in rows if a["asset_id"] in source_ids}
    _require(len(excluded_groups)==4,"expected four exploratory subject path groups")
    remaining=[a for a in rows if a["path"].split("/",1)[0] not in excluded_groups]
    selected=select_assets(remaining,independent["selection_seed"])
    _require(len(selected)==3 and [(a["asset_id"],a["size"]) for a in selected]==
             [(a["asset_id"],a["bytes"]) for a in independent["assets"]],
             "independent selection must match published pinned donor groups")
    _require(len({a["path"].split("/",1)[0] for a in selected})==3,"independent groups not distinct")


def evaluate_cell(asset,negative,positive,parameters):
    """All eligible levels; no fitting or selection on target."""
    accepted=[o for o,r in negative if r=="accepted"]
    by_level={o.level_key for o in accepted}
    report={"asset_id":asset["asset_id"],"candidate_negative_sweeps":len(negative),
            "eligible_negative_sweeps":len(accepted),"eligible_negative_levels":len(by_level),
            "quality_rejections":dict(Counter(r for _,r in negative if r!="accepted")),
            "excluded_sweeps":[{"sweep_number":o.sweep_number,"step_pA":o.level_key/1000,
                                 "reason":r} for o,r in negative if r!="accepted"],
            "positive_sweep_characterization":positive,
            "scores":{name:score(values,accepted) for name,values in parameters.items()}}
    checks=[]
    for a,b in zip(report["scores"]["engineering_default"]["levels"],
                   report["scores"]["frozen_mean"]["levels"]):
        _require(a["step_pA"]==b["step_pA"],"level mismatch")
        old,new=a["mean_rmse_mV"],b["mean_rmse_mV"]
        gain=(old-new)/old if old>0 else None
        checks.append({"step_pA":a["step_pA"],"default_rmse_mV":old,"mean_candidate_rmse_mV":new,
                       "relative_improvement":gain,
                       "pass":gain is not None and gain>=MIN_LEVEL_IMPROVEMENT and new<=MAX_LEVEL_RMSE_MV})
    report["mean_candidate_level_checks"]=checks
    if len(by_level)<MIN_LEVELS:
        report["status"]="insufficient_eligible_negative_levels"
    elif not all(x["pass"] for x in checks):
        report["status"]="independent_criteria_fail"
    else:
        report["status"]="independent_criteria_pass"
    return report


def run(cache):
    pilot=json.loads(COHORT.read_text(encoding="utf-8"))
    independent=json.loads(INDEPENDENT.read_text(encoding="utf-8"))
    parameters=validate_manifest(pilot,independent,SOURCE_REPORT.read_bytes())
    release=resolve_release(pilot)
    root=f"{API}/dandisets/{pilot['dataset_id']}/versions/{pilot['version']}"
    inventory=_read_json(root+"/assets/?page_size=100")
    _require(inventory.get("next") is None and inventory.get("count")==len(inventory["results"])==36,
             "pinned asset inventory incomplete")
    validate_selection(inventory["results"],pilot,independent)
    cache.mkdir(parents=True,exist_ok=True)
    cells=[]
    acquisition=[]
    for asset in independent["assets"]:
        path=acquire_asset(asset,cache)
        evidence=inspect_file(path,asset)
        # Keep aggregate metadata, no waveform data, donor path or clinical fields.
        acquisition.append({k:evidence[k] for k in ("asset_id","bytes","sha256","species",
                          "current_clamp_pairs","voltage_clamp_pairs","paired_samples","candidate_count")})
        negative,positive=read_cell(path,asset)
        cells.append(evaluate_cell(asset,negative,positive,parameters))
    statuses=Counter(c["status"] for c in cells)
    return {"dataset_id":release["identifier"],"version":release["version"],"doi":release["doi"],
            "citation":release["citation"],"license":release["license"],
            "verified_at":datetime.now(timezone.utc).isoformat(),
            "source_exploratory_report_sha256":independent["source_exploratory_report_sha256"],
            "experiment_role":"predeclared independent donor zero-shot evaluation; no target fit or model promotion",
            "frozen_parameters_pF_nS_mV":parameters,"acquisition":acquisition,
            "totals":{k:sum(a[k] for a in acquisition) for k in
                      ("bytes","current_clamp_pairs","voltage_clamp_pairs","paired_samples","candidate_count")},
            "donor_count":len(cells),"statuses":dict(statuses),
            "cohort_criteria_met":all(c["status"]=="independent_criteria_pass" for c in cells),
            "cells":cells}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache-dir",type=Path)
    p.add_argument("--output",type=Path,required=True)
    args=p.parse_args()
    if args.cache_dir:
        result=run(args.cache_dir)
    else:
        with tempfile.TemporaryDirectory(prefix="human-independent-") as d:
            result=run(Path(d))
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(result,indent=2,allow_nan=False)+"\n",encoding="utf-8")
    print(json.dumps({"totals":result["totals"],"statuses":result["statuses"],
                      "cohort_criteria_met":result["cohort_criteria_met"],
                      "cells":[{"asset_id":c["asset_id"],"status":c["status"],
                                "eligible_levels":c["eligible_negative_levels"],
                                "eligible_sweeps":c["eligible_negative_sweeps"],
                                "default_rmse":c["scores"]["engineering_default"]["level_balanced_mean_rmse_mV"],
                                "mean_rmse":c["scores"]["frozen_mean"]["level_balanced_mean_rmse_mV"]}
                               for c in result["cells"]]},indent=2))


if __name__=="__main__":
    main()
