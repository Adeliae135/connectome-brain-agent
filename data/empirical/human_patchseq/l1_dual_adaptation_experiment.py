"""Execute the preregistered dual-adaptation comparison on unseen human L1 files."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import tempfile

import numpy as np

from . import discover_l1_dual_adaptation as discovery
from . import dual_adaptation as dual
from . import prospective_001625 as frozen
from .acquire import _require, acquire_asset, _file_digest
from .calibrate_passive import evaluate_cell, current_key

m, voltage, prior, raw = frozen.m, frozen.voltage, frozen.prior, frozen.raw

COHORT = Path(__file__).with_name("l1_dual_adaptation_cohort.json")


def resolve_manifest():
    """Require the entire immutable metadata-only discovery to reproduce."""
    pins = json.loads(COHORT.read_text(encoding="utf-8"))
    _require(pins["status"] == "metadata_pins_ready" and pins["raw_bytes_downloaded"] == 0
             and pins["dataset_id"] == "000630" and pins["version"] == "0.230915.2257"
             and pins["selected_groups"] == len(pins["assets"]) == 5
             and pins["planned_bytes"] == 232809924
             and sum(a["bytes"] for a in pins["assets"]) == pins["planned_bytes"], "unexpected prospective pin scope")
    _require(discovery.discover() == pins, "immutable metadata and source selection differ")
    return pins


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
    ext,el,ed=dual.fit_train(train,train_levels=train_keys,passive=passive)
    comparisons={"voltage_adex":m.compare(base,held,passive=passive),
                 "dual_adaptation_adex":dual.compare(ext,held,passive=passive),
                 "default_adex":m.compare(m.DEFAULT,held,passive=passive),
                 "frozen_passive_lif":m.compare(m.DEFAULT,held,lif=True,passive=passive)}
    means={k:prior.summarize(v) for k,v in comparisons.items()}
    fits={}
    for name,fit,loss,default_loss,low,high,names in (
        ("voltage_adex",base,bl,bd,m.LOW,m.HIGH,m.NAMES),
        ("dual_adaptation_adex",ext,el,ed,dual.LOW,dual.HIGH,dual.NAMES)):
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
                      "fast_fraction_bounds":[0.,1.],"fast_tau_ms":dual.FAST_TAU_MS,
                      "model_promotion":False},
            "limitations":["Source path groups disjoint from all three previous 000630 cohorts, not proof of cross-release donor independence.",
                           "Frozen within-cell heldout current comparison, not an identified ion-channel model.",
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
        with tempfile.TemporaryDirectory(prefix="human-l1-dual-adaptation-") as d:
            result=run(Path(d))
    a.output.parent.mkdir(parents=True,exist_ok=True)
    a.output.write_text(json.dumps(result,indent=2,allow_nan=False)+"\n",encoding="utf-8")
    print(json.dumps({"totals":result["totals"],"cells":{
        c["asset_id"][:8]:{"source_status":c["source_status"],"passive":c.get("passive",{}).get("status"),
                         "active":c["active_comparison"]} for c in result["cells"]}},indent=2,allow_nan=False))


if __name__=="__main__":
    main()
