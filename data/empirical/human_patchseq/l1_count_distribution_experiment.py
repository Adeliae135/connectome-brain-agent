"""Prospective count-distribution evaluation on unseen human L1 files."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from types import SimpleNamespace
from collections import Counter
import tempfile

import numpy as np

from . import discover_l1_count_distribution as discovery
from . import count_distribution as dist
from . import prospective_001625 as frozen
from .acquire import _require, acquire_asset, _file_digest
from .calibrate_passive import evaluate_cell, current_key

m, voltage, prior, raw = frozen.m, frozen.voltage, frozen.prior, frozen.raw

COHORT = Path(__file__).with_name("l1_count_distribution_cohort.json")


def resolve_manifest():
    """Require the entire immutable metadata-only discovery to reproduce."""
    pins = json.loads(COHORT.read_text(encoding="utf-8"))
    _require(pins["status"] == "metadata_pins_ready" and pins["raw_bytes_downloaded"] == 0
             and pins["dataset_id"] == "000630" and pins["version"] == "0.230915.2257"
             and pins["selected_groups"] == len(pins["assets"]) == 6
             and pins["planned_bytes"] == 235846113
             and sum(a["bytes"] for a in pins["assets"]) == pins["planned_bytes"], "unexpected prospective pin scope")
    _require(discovery.discover() == pins, "immutable metadata and source selection differ")
    return pins


METHODS=("deterministic_adex","training_residual_ensemble","nearest_training_command")


def predict_counts(params,rows,passive):
    # Model inputs only. Strip observed response and spike arrays before
    # prediction; simulate cannot inadvertently read heldout outcomes.
    inputs=[SimpleNamespace(level_key=r.level_key,holding_pA=r.holding_pA,initial_mV=r.initial_mV) for r in rows]
    counts,*_=m.simulate(np.asarray(params)[None,:],inputs,passive=passive)
    return [int(x) for x in counts[0]]


def score_rows(rows):
    keys=sorted({r["step_pA"] for r in rows})
    if not keys:
        return {"sweeps":0,"levels":0,"means":None}
    # Equal weight per command level; equal weight within each level.
    means={}
    for method in METHODS:
        means[method]={}
        for metric in ("count_crps","any_spike_brier","mean_count_absolute_error"):
            means[method][metric]=float(np.mean([np.mean([
                r["scores"][method][metric] for r in rows if r["step_pA"]==key]) for key in keys]))
    return {"sweeps":len(rows),"levels":len(keys),"means":means}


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
    if len(train_keys)<3:
        return {"status":"insufficient_training_levels_for_distribution","parameters_optimized":False}
    lattice=np.arange(0,m.N_STEPS,voltage.SAMPLE_STRIDE)*m.DT_MS
    if any(voltage.training_voltage_mask(r,lattice).mean()<.5 for r in train):
        return {"status":"insufficient_voltage_training_coverage","parameters_optimized":False}
    # Original optimizer exactly unchanged, sees only locked training levels.
    fit,loss,default_loss=voltage.fit_voltage(train,train_levels=train_keys,passive=passive)
    train_pred=predict_counts(fit,train,passive)
    calibration=dist.fit_calibration([dist.TrainingCount(r.level_key,r.sweep_number,len(r.spikes_ms),n)
                      for r,n in zip(train,train_pred)],train_levels=train_keys,heldout_levels=held_keys)
    held_pred=predict_counts(fit,held,passive)
    # Freeze ALL forecasts before reading heldout observations for scoring.
    forecasts=[calibration.forecast(dist.Query(r.level_key,r.sweep_number,n)) for r,n in zip(held,held_pred)]
    scored=[]
    for r,n,forecast in zip(held,held_pred,forecasts):
        actual=len(r.spikes_ms)
        scored.append({"sweep_number":r.sweep_number,"step_pA":r.level_key/1000,
                       "observed_count":actual,"predicted_count":n,
                       "forecasts":{k:f.as_dict() for k,f in forecast.items()},
                       "scores":{k:f.score(actual) for k,f in forecast.items()}})
    repeated_keys={k for k,n in Counter(r["step_pA"] for r in scored).items() if n>=2}
    repeated=[r for r in scored if r["step_pA"] in repeated_keys]
    # Preserve original deterministic heldout criteria alongside distinct probabilistic scores.
    comparisons={"voltage_adex":m.compare(fit,held,passive=passive),
                 "default_adex":m.compare(m.DEFAULT,held,passive=passive),
                 "frozen_passive_lif":m.compare(m.DEFAULT,held,lif=True,passive=passive)}
    _require([r["predicted_spike_count"] for r in comparisons["voltage_adex"]]==held_pred,
             "forecast and deterministic comparison disagree")
    means={k:prior.summarize(v) for k,v in comparisons.items()}
    criteria=[prior.acceptance(r) for r in comparisons["voltage_adex"]]
    bound=bool(np.any(fit-m.LOW<1e-6) or np.any(m.HIGH-fit<1e-6))
    gain=all(means["voltage_adex"]["mean_count_error"]<=.9*means[k]["mean_count_error"]
             and means[k]["mean_count_error"]>0 for k in ("default_adex","frozen_passive_lif"))
    passed=all(r["pass"] for r in criteria) and gain and not bound
    return {"status":"compared","parameters_optimized":True,"frozen_passive":dict(zip(prior.PASSIVE_KEYS,passive)),
            "train_sweeps":len(train),"heldout_sweeps":len(held),"train_levels_pA":list(pre["split_levels_pA"]["train"]),
            "heldout_levels_pA":list(pre["split_levels_pA"]["heldout"]),
            "deterministic_fit":{"status":"exploratory_active_pass" if passed else "exploratory_active_fail",
                "parameters":dict(zip(m.NAMES,map(float,fit))),"training_loss":loss,"default_training_loss":default_loss,
                "bound_touched":bound,"count_error_improves_vs_both_baselines":gain,"criteria":criteria},
            "heldout_means":means,"heldout_comparisons":comparisons,
            "training_count_records":[{"step_pA":r.level_key/1000,"sweep_number":r.sweep_number,
                     "observed_count":len(r.spikes_ms),"fitted_count":n} for r,n in zip(train,train_pred)],
            "distribution_scores":{"all_heldout":score_rows(scored),"repeated_heldout_levels":score_rows(repeated)},
            "scored_observations":scored}


def evaluate_file(path,asset):
    from pynwb import NWBHDF5IO
    _require(path.stat().st_size==asset["bytes"] and _file_digest(path)==asset["sha256"],"pinned asset integrity differs")
    # Source validation errors stay visible and do not become a fit.
    try:
        with NWBHDF5IO(str(path),"r",load_namespaces=True) as io:
            inv,neg,pos,active,rows=frozen.inspect_nwb(io.read())
    except (ValueError,TypeError,AttributeError) as e:
        return {**asset,"source_status":"invalid_source_inventory","source_rejection":type(e).__name__+": "+str(e),
                "active_comparison":{"status":"not_eligible_source","parameters_optimized":False}}
    passive=evaluate_cell(asset,neg,pos)
    preflight=raw.active_preflight(active,passive["status"])
    cell={**asset,"source_status":"verified","source_inventory":inv,"passive":passive,"active_preflight":preflight}
    cell["active_comparison"]=evaluate(cell,rows)
    return cell


def summarize(pins, cells):
    _require(len(cells) == len(pins["assets"]) and
             [{k:c[k] for k in ("asset_id","bytes","sha256")} for c in cells] == pins["assets"],
             "source result pins differ")
    valid = [c for c in cells if c["source_status"] == "verified"]
    _require(all(c["source_status"] in {"verified","invalid_source_inventory"} for c in cells), "unexpected source status")
    keys = ("clamp_pair_inventory","current_clamp_pairs","voltage_clamp_pairs","paired_samples","candidate_count")
    totals = {"bytes":sum(a["bytes"] for a in cells),"verified_files":len(valid),
              "source_invalid_files":len(cells)-len(valid),
              **{k:sum(a["source_inventory"][k] for a in valid) for k in keys},
              "rejected_pairs":sum(sum(a["source_inventory"]["rejected_pair_counts"].values()) for a in valid),
              "prospective_dropout_rejections":sum(x["status"]=="suspected_zero_flatline_through_recovery"
                        for a in valid for x in a["active_preflight"]["positive_sweeps"])}
    _require(totals["current_clamp_pairs"]+totals["voltage_clamp_pairs"]+totals["rejected_pairs"]==totals["clamp_pair_inventory"],
             "source pair accounting differs")
    v = frozen.voltage
    return {"dataset_id":"DANDI:000630","version":pins["version"],"doi":pins["doi"],"license":pins["license"],
            "cells":cells,"totals":totals,
            "policy":{"seed":m.SEED,"search_count":m.SEARCH_COUNT,"refine_count":m.REFINE_COUNT,
                      "dt_ms":m.DT_MS,"voltage_weight":v.VOLTAGE_WEIGHT,"latency_weight":v.LATENCY_WEIGHT,
                      "probabilistic_methods":list(METHODS),"score_weighting":"equal_command_level_then_cell",
                      "residuals":"training_in_sample_only",
                      "model_promotion":False},
            "limitations":["Source path groups disjoint from all four previous 000630 cohorts, not proof of cross-release donor independence.",
                           "Count distribution only, no mechanistic stochastic model or timing distribution calibration.",
                           "Training residuals are in-sample; repeated heldout groups may be absent.",
                           "No source or model failures omitted; no runtime or parameter promotion."]}


def run(cache_dir):
    pins = resolve_manifest()
    cache_dir.mkdir(parents=True, exist_ok=True)
    cells = []
    for asset in pins["assets"]:
        # Shared original source-quality and heldout fitting criteria.
        c = evaluate_file(acquire_asset(asset,cache_dir),asset)
        cells.append(c)
        print(c["asset_id"][:8],c["source_status"],c["active_comparison"]["status"],flush=True)
    return summarize(pins,cells)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache-dir",type=Path)
    p.add_argument("--output",type=Path,required=True)
    a=p.parse_args()
    if a.cache_dir:
        result=run(a.cache_dir)
    else:
        with tempfile.TemporaryDirectory(prefix="human-l1-count-distribution-") as d:
            result=run(Path(d))
    a.output.parent.mkdir(parents=True,exist_ok=True)
    a.output.write_text(json.dumps(result,indent=2,allow_nan=False)+"\n",encoding="utf-8")
    print(json.dumps({"totals":result["totals"],"cells":{
        c["asset_id"][:8]:{"source_status":c["source_status"],"passive":c.get("passive",{}).get("status"),
                         "active":c["active_comparison"]} for c in result["cells"]}},indent=2,allow_nan=False))


if __name__=="__main__":
    main()
