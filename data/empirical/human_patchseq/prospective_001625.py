"""Prospective acquisition and frozen-protocol persistent inward comparison."""
from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
import re
import tempfile

import numpy as np

from . import additional_active as m
from . import l1_raw_calibration as raw
from . import l1_voltage_calibration as voltage
from . import l1_active_calibration as prior
from . import persistent_inward as inward
from . import discover_future_human_cohort as discovery
from .future_recording_qc import prospective_active_observation
from .acquire import API,HUMAN_SPECIES_ID,_is_open,_read_json,_require,_file_digest,acquire_asset,paired_arrays,square_main_pulse
from .additional_release import RESPONSE,STIMULUS,clamp_inventory
from .calibrate_passive import current_key,evaluate_cell,inspect_observation,positive_crossings

COHORT=Path(__file__).with_name("prospective_001625_cohort.json")


def resolve_pinned(cohort):
    # Do not discover a new/latest version after the metadata-only lock.
    _require((cohort["dataset_id"],cohort["version"],cohort["doi"],cohort["license"],
              cohort["selection_seed"],cohort["max_asset_bytes"],cohort["max_total_bytes"],
              cohort["source_files"],cohort["source_subject_groups"],cohort["selected_groups"],cohort["planned_bytes"])==
             ("001625","0.251020.1639","10.48324/dandi.001625/0.251020.1639","spdx:CC-BY-4.0",
              discovery.SEED,discovery.MAX_ASSET_BYTES,discovery.MAX_TOTAL_BYTES,87,8,6,214037327),
             "prospective release pin differs")
    assets=cohort["assets"]
    _require(len(assets)==6 and len({a["asset_id"] for a in assets})==6
             and sum(a["bytes"] for a in assets)==214037327,"invalid pinned scope")
    for a in assets:
        _require(re.fullmatch(r"[0-9a-f]{8}-(?:[0-9a-f]{4}-){3}[0-9a-f]{12}",a["asset_id"])
                 and re.fullmatch(r"[0-9a-f]{64}",a["sha256"])
                 and type(a["bytes"]) is int and 0<a["bytes"]<=discovery.MAX_ASSET_BYTES,"invalid pin")
    root=f"{API}/dandisets/001625/versions/{cohort['version']}"
    metadata=_read_json(root+"/")
    _require(metadata.get("identifier")=="DANDI:001625" and metadata.get("version")==cohort["version"]
             and metadata.get("doi")==cohort["doi"] and metadata.get("publishedBy")
             and _is_open(metadata) and metadata.get("license")==[cohort["license"]],"release identity/access/license mismatch")
    summary=metadata["assetsSummary"]
    _require(summary["numberOfFiles"]==87 and summary["numberOfSubjects"]==8
             and {x.get("identifier") for x in summary["species"]}=={HUMAN_SPECIES_ID},"release inventory/species mismatch")
    listing=_read_json(root+"/assets/?page=1&page_size=100")
    rows=listing["results"]
    _require(listing.get("count")==len(rows)==87 and listing.get("next") is None
             and len({r["asset_id"] for r in rows})==len({r["path"] for r in rows})==87,"incomplete release listing")
    selected=discovery.select_assets(rows)
    _require([(r["asset_id"],r["size"]) for r in selected]==[(a["asset_id"],a["bytes"]) for a in assets],
             "prospective metadata selection differs")
    return metadata


def inspect_nwb(nwb):
    _require(nwb.subject is not None and isinstance(nwb.subject.species,str) and
             nwb.subject.species.casefold() in {"homo sapiens","homo sapiens - human","human"},"expected human source")
    responses,response_aux=clamp_inventory(list(nwb.acquisition.values()),RESPONSE)
    stimuli,stimulus_aux=clamp_inventory(list(nwb.stimulus.values()),STIMULUS)
    _require(responses and responses.keys()==stimuli.keys(),"unpaired clamp inventory")
    counts,rejected,waveform=Counter(),Counter(),Counter()
    samples=0
    negative,positive,active,rows=[],[],[],[]
    for number in sorted(responses):
        try:
            vv,ii,rate,kind=paired_arrays(responses[number],stimuli[number])
        except (ValueError,TypeError,AttributeError) as e:
            rejected[type(e).__name__+": "+str(e)]+=1
            continue
        samples+=len(vv)
        counts[kind]+=1
        if kind!="CurrentClampSeries":
            continue
        v,i=vv*1e3,ii*1e12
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
                status,obs,diagnostic="predeclared_current_range",None,None
            else:
                obs,status,diagnostic=prospective_active_observation(v,i,rate,pulse,number)
            if obs is not None:
                rows.append(obs)
            active.append({"sweep_number":number,"step_pA":key/1000,"status":status,
                           "observed_qualified_spikes":len(obs.spikes_ms) if obs is not None else None,
                           "prospective_recording_qc":diagnostic})
    inventory={"clamp_pair_inventory":len(responses),"current_clamp_pairs":counts["CurrentClampSeries"],
               "voltage_clamp_pairs":counts["VoltageClampSeries"],"rejected_pair_counts":dict(rejected),
               "response_auxiliary":response_aux,"stimulus_auxiliary":stimulus_aux,
               "paired_samples":samples,"waveform_classification_counts":dict(waveform),"candidate_count":waveform["candidate"]}
    _require(counts["CurrentClampSeries"]+counts["VoltageClampSeries"]+sum(rejected.values())==len(responses)
             and len(active)==len(positive) and len(negative)+len(positive)==waveform["candidate"],"pair/candidate accounting differs")
    return inventory,negative,positive,active,rows


def evaluate(cell,rows):
    pre=cell["active_preflight"]
    if pre["status"]!="eligible_for_separate_active_fit_not_fitted":
        return {"status":pre["status"],"parameters_optimized":False}
    passive=tuple(cell["passive"]["fit"][k] for k in prior.PASSIVE_KEYS)
    train_keys=tuple(current_key(k) for k in pre["split_levels_pA"]["train"])
    held_keys=tuple(current_key(k) for k in pre["split_levels_pA"]["heldout"])
    train=sorted((r for r in rows if r.level_key in train_keys),key=lambda r:(r.level_key,r.sweep_number))
    held=sorted((r for r in rows if r.level_key in held_keys),key=lambda r:(r.level_key,r.sweep_number))
    _require(len(train)+len(held)==len(rows) and len({r.sweep_number for r in rows})==len(rows)
             and set(train_keys).isdisjoint(held_keys),"unassigned or duplicate observation")
    _require(tuple(sorted({r.level_key for r in train}))==train_keys
             and tuple(sorted({r.level_key for r in held}))==held_keys,"missing locked level")
    lattice=np.arange(0,m.N_STEPS,voltage.SAMPLE_STRIDE)*m.DT_MS
    if any(voltage.training_voltage_mask(r,lattice).mean()<.5 for r in train):
        return {"status":"insufficient_voltage_training_coverage","parameters_optimized":False}
    # Both candidates use only training data and equal search budgets.
    base,bl,bd=voltage.fit_voltage(train,train_levels=train_keys,passive=passive)
    ext,el,ed=inward.fit_train(train,train_levels=train_keys,passive=passive)
    comparisons={"voltage_adex":m.compare(base,held,passive=passive),
                 "persistent_inward_adex":inward.compare(ext,held,passive=passive),
                 "default_adex":m.compare(m.DEFAULT,held,passive=passive),
                 "frozen_passive_lif":m.compare(m.DEFAULT,held,lif=True,passive=passive)}
    means={k:prior.summarize(v) for k,v in comparisons.items()}
    fits={}
    for name,fit,loss,default_loss,low,high,names in (
        ("voltage_adex",base,bl,bd,m.LOW,m.HIGH,m.NAMES),
        ("persistent_inward_adex",ext,el,ed,inward.LOW,inward.HIGH,inward.NAMES)):
        criteria=[prior.acceptance(r) for r in comparisons[name]]
        bound=bool(np.any(fit-low<1e-6) or np.any(high-fit<1e-6))
        gain=all(means[name]["mean_count_error"]<=.9*means[k]["mean_count_error"]
                 and means[k]["mean_count_error"]>0 for k in ("default_adex","frozen_passive_lif"))
        passed=all(r["pass"] for r in criteria) and gain and not bound
        fits[name]={"status":"exploratory_active_pass" if passed else "exploratory_active_fail",
                    "parameters":dict(zip(names,map(float,fit))),"training_loss":loss,"default_training_loss":default_loss,
                    "bound_touched":bound,"count_error_improves_vs_both_baselines":gain,"criteria":criteria}
    return {"status":"compared","parameters_optimized":True,"frozen_passive":dict(zip(prior.PASSIVE_KEYS,passive)),
            "train_sweeps":len(train),"heldout_sweeps":len(held),"train_levels_pA":list(pre["split_levels_pA"]["train"]),
            "heldout_levels_pA":list(pre["split_levels_pA"]["heldout"]),"fits":fits,
            "heldout_means":means,"heldout_comparisons":comparisons}


def evaluate_file(path,asset):
    from pynwb import NWBHDF5IO
    _require(path.stat().st_size==asset["bytes"] and _file_digest(path)==asset["sha256"],"pinned asset integrity differs")
    # Source validation errors stay visible and do not become a fit.
    try:
        with NWBHDF5IO(str(path),"r",load_namespaces=True) as io:
            inv,neg,pos,active,rows=inspect_nwb(io.read())
    except (ValueError,TypeError,AttributeError) as e:
        return {**asset,"source_status":"invalid_source_inventory","source_rejection":type(e).__name__+": "+str(e),
                "active_comparison":{"status":"not_eligible_source","parameters_optimized":False}}
    passive=evaluate_cell(asset,neg,pos)
    preflight=raw.active_preflight(active,passive["status"])
    cell={**asset,"source_status":"verified","source_inventory":inv,"passive":passive,"active_preflight":preflight}
    cell["active_comparison"]=evaluate(cell,rows)
    return cell


def run(cache_dir):
    cohort=json.loads(COHORT.read_text(encoding="utf-8"))
    metadata=resolve_pinned(cohort)
    cache_dir.mkdir(parents=True,exist_ok=True)
    cells=[]
    for asset in cohort["assets"]:
        c=evaluate_file(acquire_asset(asset,cache_dir),asset)
        cells.append(c)
        print(c["asset_id"][:8],c["source_status"],c["active_comparison"]["status"],flush=True)
    valid=[c for c in cells if c["source_status"]=="verified"]
    keys=("clamp_pair_inventory","current_clamp_pairs","voltage_clamp_pairs","paired_samples","candidate_count")
    return {"dataset_id":"DANDI:001625","version":cohort["version"],"doi":cohort["doi"],"license":cohort["license"],
            "citation":metadata["citation"],"cells":cells,
            "totals":{"bytes":sum(a["bytes"] for a in cells),"verified_files":len(valid),"source_invalid_files":len(cells)-len(valid),
                      **{k:sum(a["source_inventory"][k] for a in valid) for k in keys},
                      "rejected_pairs":sum(sum(a["source_inventory"]["rejected_pair_counts"].values()) for a in valid),
                      "prospective_dropout_rejections":sum(x["status"]=="suspected_zero_flatline_through_recovery"
                         for a in valid for x in a["active_preflight"]["positive_sweeps"])},
            "policy":{"seed":m.SEED,"search_count":m.SEARCH_COUNT,"refine_count":m.REFINE_COUNT,
                      "dt_ms":m.DT_MS,"voltage_weight":voltage.VOLTAGE_WEIGHT,"latency_weight":voltage.LATENCY_WEIGHT,
                      "inward_conductance_bounds_nS":[0.,2.],"reversal_mV":inward.REVERSAL_MV,
                      "activation_half_mV":inward.HALF_MV,"activation_slope_mV":inward.SLOPE_MV,
                      "model_promotion":False},
            "limitations":["New release path groups, not established independent donors across releases.",
                           "Exploratory within-cell heldout currents, phenomenological inward current not identified ion channel.",
                           "Source failures retained; past tests and quality unchanged, no runtime or parameter promotion."]}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache-dir",type=Path)
    p.add_argument("--output",type=Path,required=True)
    a=p.parse_args()
    if a.cache_dir:
        report=run(a.cache_dir)
    else:
        with tempfile.TemporaryDirectory(prefix="prospective-001625-") as d:
            report=run(Path(d))
    a.output.parent.mkdir(parents=True,exist_ok=True)
    a.output.write_text(json.dumps(report,indent=2,allow_nan=False)+"\n",encoding="utf-8")
    print(json.dumps({"totals":report["totals"],
        "cells":{c["asset_id"][:8]:{"source_status":c["source_status"],"passive":c.get("passive",{}).get("status"),
        "active":c["active_comparison"]} for c in report["cells"]}},indent=2,allow_nan=False))


if __name__=="__main__":
    main()
