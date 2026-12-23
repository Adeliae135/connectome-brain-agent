"""Bounded actual human L1 NWB acquisition and locked per-cell preflight.

Use the paper-cited published DANDI 000630 release. No cross-release
specimen linkage or donor independence assumed. Source pairs must meet
the same strict validation as 000337. Active preflight is computed
without active fitting; only subsequent accepted-passive cells and
complete grouped positive levels can be candidates for a separate test.
"""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import re
import tempfile
import math

import numpy as np

from .acquire import (API, HUMAN_SPECIES_ID, _file_digest, _is_open, _read_json,
                      _require, acquire_asset, paired_arrays, square_main_pulse)
from .additional_release import RESPONSE, STIMULUS, clamp_inventory
from .calibrate_passive import (BASELINE_DRIFT_MAX_MV, current_key, evaluate_cell,
                                inspect_observation, positive_crossings)
from .additional_active import detect_spikes, read_observation, THRESHOLD_MV

COHORT = Path(__file__).with_name("l1_raw_cohort.json")
SEED = "20261223-human-l1-000630"
MAX_ASSET_BYTES = 80_000_000
MAX_TOTAL_BYTES = 240_000_000
MAX_ASSETS = 6


def select_assets(rows):
    groups = {}
    for row in rows:
        path,size=row["path"],row["size"]
        if not path.endswith(".nwb") or type(size) is not int or not 0<size<=MAX_ASSET_BYTES:
            continue
        group=path.split("/",1)[0]
        _require(group.startswith("sub-") and "/" in path,"invalid subject-path group")
        groups.setdefault(group,[]).append(row)
    selected=[]
    for group in sorted(groups,key=lambda g:hashlib.sha256(f"{SEED}:{g}".encode()).hexdigest()):
        row=min(groups[group],key=lambda r:(r["size"],r["path"]))
        if sum(r["size"] for r in selected)+row["size"]<=MAX_TOTAL_BYTES:
            selected.append(row)
        if len(selected)==MAX_ASSETS:
            break
    return selected


def resolve_release(cohort):
    _require((cohort["dataset_id"],cohort["version"],cohort["doi"],cohort["license"])==
             ("000630","0.230915.2257","10.48324/dandi.000630/0.230915.2257","spdx:CC-BY-4.0"),
             "unexpected paper-cited release")
    _require((cohort["selection_seed"],cohort["max_asset_bytes"],cohort["max_total_bytes"])==
             (SEED,MAX_ASSET_BYTES,MAX_TOTAL_BYTES),"selection policy changed")
    assets=cohort["assets"]
    _require(1<=len(assets)<=MAX_ASSETS and len({a["asset_id"] for a in assets})==len(assets),
             "invalid asset inventory")
    for a in assets:
        _require(re.fullmatch(r"[0-9a-f]{8}-(?:[0-9a-f]{4}-){3}[0-9a-f]{12}",a["asset_id"])
                 and re.fullmatch(r"[0-9a-f]{64}",a["sha256"]) and
                 type(a["bytes"]) is int and 0<a["bytes"]<=MAX_ASSET_BYTES,"invalid asset pin")
    _require(sum(a["bytes"] for a in assets)<=MAX_TOTAL_BYTES,"total download budget exceeded")
    root=f"{API}/dandisets/000630/versions/{cohort['version']}"
    version=_read_json(root+"/")
    _require(version.get("identifier")=="DANDI:000630" and version.get("version")==cohort["version"]
             and version.get("doi")==cohort["doi"] and version.get("publishedBy") and _is_open(version)
             and version.get("license")==[cohort["license"]],"release identity/access/license mismatch")
    summary=version["assetsSummary"]
    _require({s.get("identifier") for s in summary["species"]}=={HUMAN_SPECIES_ID}
             and summary["numberOfFiles"]==210 and summary["numberOfSubjects"]==53,
             "release species/inventory mismatch")
    # Exact bounded complete pagination (API omits count on some later pages).
    rows=[]
    for page,n in ((1,100),(2,100),(3,10)):
        data=_read_json(root+f"/assets/?page={page}&page_size=100")
        _require(data.get("count")==210 if page==1 else data.get("count") in (None,210),
                 "release count differs")
        _require(len(data["results"])==n,"incomplete release page")
        next_url=root+f"/assets/?page={page+1}&page_size=100" if page<3 else None
        _require(data.get("next")==next_url,"pagination differs")
        rows.extend(data["results"])
    _require(len({r["asset_id"] for r in rows})==210 and len({r["path"] for r in rows})==210,
             "duplicate release inventory")
    chosen=select_assets(rows)
    _require([(r["asset_id"],r["size"]) for r in chosen]==[(a["asset_id"],a["bytes"]) for a in assets],
             "selection differs from predeclared pins")
    return version


def active_positive_split(levels):
    levels=sorted(set(k for k in levels if 0<k<=250000))
    if len(levels)<5:
        return {"train":[],"heldout":[],"unassigned":levels}
    held=[k for i,k in enumerate(levels) if i%3==1 and i<len(levels)-1]
    return {"train":[k for k in levels if k not in held],"heldout":held,"unassigned":[]}


def positive_quality(voltage,rate,pulse):
    a,b=pulse["start_sample"],pulse["end_sample_exclusive"]
    quiet=math.ceil(.1*rate)
    _require(a>=quiet and b+quiet<=len(voltage),"missing active baseline/recovery")
    if abs((b-a)*1000/rate-1000.)>1e-6:
        return None,"non_1s_active_scope"
    pre=voltage[a-quiet:a]
    drift=abs(float(np.median(pre[:quiet//2]))-float(np.median(pre[quiet//2:])))
    if drift>BASELINE_DRIFT_MAX_MV:
        return None,"unstable_voltage_baseline"
    if np.max(pre)>=THRESHOLD_MV:
        return None,"baseline_suprathreshold"
    times,ambiguous=detect_spikes(voltage[a:b],rate)
    if ambiguous:
        return None,"ambiguous_spike_crossing"
    return int(len(times)),"accepted"


def inspect_nwb(nwb,*,active_observations=None):
    # This older source uses capitalization variants of the human species
    # name. The pinned provider species identifier is independently human.
    _require(nwb.subject is not None and isinstance(nwb.subject.species,str)
             and nwb.subject.species.casefold() in {"homo sapiens","homo sapiens - human","human"},
             "expected explicitly human NWB subject")
    responses,response_aux=clamp_inventory(list(nwb.acquisition.values()),RESPONSE)
    stimuli,stimulus_aux=clamp_inventory(list(nwb.stimulus.values()),STIMULUS)
    _require(responses and responses.keys()==stimuli.keys(),"unpaired clamp inventory")
    counts,rejected,waveform=Counter(),Counter(),Counter()
    paired_samples=0
    negative,positive,active=[],[],[]
    for number in sorted(responses):
        try:
            v,i,rate,kind=paired_arrays(responses[number],stimuli[number])
        except (ValueError,TypeError,AttributeError) as e:
            rejected[type(e).__name__+": "+str(e)]+=1
            continue
        paired_samples+=len(v)
        counts[kind]+=1
        if kind!="CurrentClampSeries":
            continue
        v,i=v*1e3,i*1e12
        _require(np.isfinite(v).all() and np.isfinite(i).all(),"nonfinite SI conversion")
        pulse=square_main_pulse(i,rate)
        waveform[pulse["status"]]+=1
        if pulse["status"]!="candidate":
            continue
        key=current_key(pulse["step_pA"])
        if key<0:
            negative.append(inspect_observation(v,i,rate,pulse,number))
        elif key>0:
            positive.append({"sweep_number":number,"step_pA":key/1000,
                             **positive_crossings(v,rate,pulse)})
            if key>250000:
                spikes,status=None,"predeclared_current_range"
            else:
                spikes,status=positive_quality(v,rate,pulse)
            if active_observations is not None and status=="accepted":
                obs,obs_status=read_observation(v,i,rate,pulse,number,allowed_levels=(key,))
                _require(obs_status=="accepted" and len(obs.spikes_ms)==spikes,
                         "active observation differs from preflight")
                active_observations.append(obs)
            active.append({"sweep_number":number,"step_pA":key/1000,
                           "status":status,"observed_qualified_spikes":spikes})
    inventory={"clamp_pair_inventory":len(responses),"current_clamp_pairs":counts["CurrentClampSeries"],
               "voltage_clamp_pairs":counts["VoltageClampSeries"],"rejected_pair_counts":dict(rejected),
               "response_auxiliary":response_aux,"stimulus_auxiliary":stimulus_aux,
               "paired_samples":paired_samples,"waveform_classification_counts":dict(waveform),
               "candidate_count":waveform["candidate"]}
    _require(counts["CurrentClampSeries"]+counts["VoltageClampSeries"]+sum(rejected.values())==len(responses),
             "pair accounting mismatch")
    _require(len(active)==len(positive) and len(negative)+len(positive)==waveform["candidate"],
             "candidate accounting mismatch")
    return inventory,negative,positive,active


def active_preflight(rows,passive_status):
    # Lock group assignment from declared command/duration scope only, not
    # from response QC. Excluded >250pA or non-1s conditions remain visible.
    in_scope=[r for r in rows if r["status"] not in {"predeclared_current_range","non_1s_active_scope"}]
    assigned=active_positive_split([current_key(r["step_pA"]) for r in in_scope])
    accepted={current_key(r["step_pA"]) for r in in_scope if r["status"]=="accepted"}
    missing_train=set(assigned["train"])-accepted
    missing_hold=set(assigned["heldout"])-accepted
    if passive_status!="exploratory_criteria_pass":
        status="not_eligible_passive_criteria"
    elif not assigned["heldout"]:
        status="insufficient_distinct_positive_levels"
    elif missing_train or missing_hold:
        status="insufficient_quality_after_locked_split"
    else:
        status="eligible_for_separate_active_fit_not_fitted"
    return {"status":status,"split_levels_pA":{k:[x/1000 for x in v] for k,v in assigned.items()},
            "missing_train_levels_pA":sorted(k/1000 for k in missing_train),
            "missing_heldout_levels_pA":sorted(k/1000 for k in missing_hold),
            "positive_sweeps":rows}


def evaluate_file(path,asset,*,active_observations=None):
    from pynwb import NWBHDF5IO
    _require(path.stat().st_size==asset["bytes"] and _file_digest(path)==asset["sha256"],
             "pinned file integrity differs")
    with NWBHDF5IO(str(path),"r",load_namespaces=True) as io:
        inv,negative,positive,active=inspect_nwb(io.read(),active_observations=active_observations)
    passive=evaluate_cell(asset,negative,positive)
    return {**asset,"source_inventory":inv,"passive":passive,
            "active_preflight":active_preflight(active,passive["status"])}


def run(cache_dir):
    cohort=json.loads(COHORT.read_text(encoding="utf-8"))
    version=resolve_release(cohort)
    cache_dir.mkdir(parents=True,exist_ok=True)
    cells=[evaluate_file(acquire_asset(a,cache_dir),a) for a in cohort["assets"]]
    keys=("clamp_pair_inventory","current_clamp_pairs","voltage_clamp_pairs","paired_samples","candidate_count")
    return {"dataset_id":"DANDI:000630","version":cohort["version"],"doi":cohort["doi"],
            "license":cohort["license"],"citation":version["citation"],"cells":cells,
            "totals":{"bytes":sum(a["bytes"] for a in cells),**{k:sum(a["source_inventory"][k] for a in cells) for k in keys},
                      "rejected_pairs":sum(sum(a["source_inventory"]["rejected_pair_counts"].values()) for a in cells)},
            "limitations":["Selected metadata-disjoint subject-path groups within this source only; cross-release independence not established.",
                            "Exploratory within-cell fitting; no inferred link to author processed multimodal data.",
                            "Active preflight uses locked current levels, quality conditions and no optimization.",
                            "No raw traces, patient metadata or model promotion."]}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache-dir",type=Path)
    p.add_argument("--output",type=Path,required=True)
    a=p.parse_args()
    if a.cache_dir:
        report=run(a.cache_dir)
    else:
        with tempfile.TemporaryDirectory(prefix="human-l1-raw-") as d:
            report=run(Path(d))
    a.output.parent.mkdir(parents=True,exist_ok=True)
    a.output.write_text(json.dumps(report,indent=2,allow_nan=False)+"\n",encoding="utf-8")
    print(json.dumps({"totals":report["totals"],
                      "passive_statuses":{c["asset_id"]:c["passive"]["status"] for c in report["cells"]},
                      "active_statuses":{c["asset_id"]:c["active_preflight"]["status"] for c in report["cells"]}},indent=2))


if __name__=="__main__":
    main()
