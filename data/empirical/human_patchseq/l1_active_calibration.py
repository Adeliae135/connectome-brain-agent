"""Training-only active fits of all four predeclared DANDI 000630 cells.

Source, passive values, and positive current partitions are fixed to the
independent raw-cohort preflight. Neither failed cells nor heldout levels
are reallocated. Results are within-cell exploratory evidence only.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import tempfile

import numpy as np

from . import additional_active as model
from . import l1_raw_calibration as raw
from .acquire import _require, acquire_asset
from .calibrate_passive import current_key

# Frozen from the preceding passive-only cohort, prior to active search.
# (C, gL, EL), distinct train and heldout pA, counts of all qualified repeats.
PINS = {
    "21709aac-59ac-49f1-bd67-e7f26984364b": (
        (26.18822577647908, 2.7696905224784762, -63.229088231078094),
        (10,14,16,20,48,88), (12,18,68),
        {10:[0],12:[0],14:[0],16:[0],18:[2],20:[2,2,3],48:[22],68:[35],88:[43]}),
    "08c455ea-3154-45b8-b9cc-658db105e334": (
        (53.17451616439512,5.162334162443768,-62.540049627517),
        (40,70,90,110), (50,), {40:[0],50:[5],70:[12],90:[16],110:[19]}),
    "1c443fec-afbf-46fb-93ab-79c125fdd216": (
        (57.020964518893926,3.639466085415476,-66.07284748384777),
        (20,70,110,190), (30,150), {20:[0],30:[5],70:[17],110:[30],150:[39],190:[51]}),
    "0f28edea-b0b3-46de-bef6-bd061b6b564f": (
        (25.62936271689938,3.1362776271627717,-65.58590166183131),
        (10,40,60,80), (20,), {10:[0],20:[1],40:[3],60:[3],80:[4]}),
}
INELIGIBLE = {"12ffcf17-0a76-43e2-b45d-ce96a5e6c34a",
              "e100481a-da3f-4592-912e-4f94ce752030"}
PASSIVE_KEYS = ("capacitance_pF","leak_conductance_nS","resting_potential_mV")


def acceptance(row):
    count_ok=row["count_absolute_error"]<=max(2,.2*row["actual_spike_count"])
    silent=row["actual_spike_count"]==row["predicted_spike_count"]==0
    latency_ok=silent or (row["first_spike_abs_error_ms"] is not None
                          and row["first_spike_abs_error_ms"]<=10.)
    event_ok=row["event_f1_5ms"]>=.5
    voltage_ok=(row["subthreshold_coverage"]>=.5 and row["subthreshold_rmse_mV"] is not None
                and row["subthreshold_rmse_mV"]<=5.)
    return {"step_pA":row["step_pA"],"sweep_number":row["sweep_number"],
            "count_ok":bool(count_ok),"latency_ok":bool(latency_ok),"latency_not_applicable":bool(silent),
            "event_ok":bool(event_ok),"voltage_ok":bool(voltage_ok),
            "pass":bool(count_ok and latency_ok and event_ok and voltage_ok)}


def summarize(rows):
    levels=[current_key(r["step_pA"]) for r in rows]
    metrics={}
    for src,dst in (("count_absolute_error","mean_count_error"),
                    ("event_f1_5ms","mean_event_f1"),
                    ("subthreshold_rmse_mV","mean_subthreshold_rmse_mV")):
        values=[r[src] for r in rows]
        metrics[dst]=float(model.level_balanced_mean(values,levels)) if None not in values else None
    return metrics


def evaluate(cell,rows):
    asset=cell["asset_id"]
    preflight=cell["active_preflight"]
    if asset in INELIGIBLE:
        _require(cell["passive"]["status"]=="insufficient_quality_after_locked_split"
                 and preflight["status"]=="not_eligible_passive_criteria",
                 "ineligible cell changed")
        return {"status":"not_eligible_passive_criteria","parameters_optimized":False}
    _require(asset in PINS and cell["passive"]["status"]=="exploratory_criteria_pass"
             and preflight["status"]=="eligible_for_separate_active_fit_not_fitted",
             "unexpected active eligibility")
    passive,train_pa,held_pa,expected_counts=PINS[asset]
    _require(np.allclose([cell["passive"]["fit"][k] for k in PASSIVE_KEYS],passive,
                         atol=1e-5,rtol=0),"frozen passive parameters differ")
    _require(preflight["split_levels_pA"]=={"train":list(train_pa),"heldout":list(held_pa),"unassigned":[]},
             "locked current partition differs")
    train_keys,held_keys=tuple(k*1000 for k in train_pa),tuple(k*1000 for k in held_pa)
    train=sorted((r for r in rows if r.level_key in train_keys),key=lambda r:(r.level_key,r.sweep_number))
    held=sorted((r for r in rows if r.level_key in held_keys),key=lambda r:(r.level_key,r.sweep_number))
    _require(len(train)+len(held)==len(rows) and len({r.sweep_number for r in rows})==len(rows),
             "unassigned or duplicate qualified observation")
    observed={}
    for r in rows:
        observed.setdefault(r.level_key/1000,[]).append(len(r.spikes_ms))
    _require({k:sorted(v) for k,v in observed.items()}==expected_counts,"qualified repeats differ")
    # The optimizer receives training rows only. No heldout-dependent tuning.
    fit,loss,default_loss=model.fit_train(train,train_levels=train_keys,passive=passive)
    comparisons={"fitted":model.compare(fit,held,passive=passive),
                 "default_adex":model.compare(model.DEFAULT,held,passive=passive),
                 "frozen_passive_lif":model.compare(model.DEFAULT,held,lif=True,passive=passive)}
    means={name:summarize(items) for name,items in comparisons.items()}
    criteria=[acceptance(r) for r in comparisons["fitted"]]
    improves=all(means["fitted"]["mean_count_error"]<=.9*means[k]["mean_count_error"]
                 and means[k]["mean_count_error"]>0 for k in ("default_adex","frozen_passive_lif"))
    bound=bool(np.any(fit-model.LOW<1e-6) or np.any(model.HIGH-fit<1e-6))
    passed=all(c["pass"] for c in criteria) and improves and not bound
    return {"status":"exploratory_active_pass" if passed else "exploratory_active_fail",
            "parameters_optimized":True,"frozen_passive":dict(zip(PASSIVE_KEYS,passive)),
            "parameters":dict(zip(model.NAMES,map(float,fit))),"training_loss":loss,
            "default_training_loss":default_loss,"bound_touched":bound,
            "train_levels_pA":list(train_pa),"heldout_levels_pA":list(held_pa),
            "train_sweeps":len(train),"heldout_sweeps":len(held),
            "heldout_comparisons":comparisons,"heldout_means":means,"criteria":criteria,
            "count_error_improves_vs_both_baselines":improves}


def run(cache_dir):
    cohort=json.loads(raw.COHORT.read_text(encoding="utf-8"))
    version=raw.resolve_release(cohort)
    _require({a["asset_id"] for a in cohort["assets"]}==set(PINS)|INELIGIBLE,"cohort changed")
    cache_dir.mkdir(parents=True,exist_ok=True)
    cells=[]
    for asset in cohort["assets"]:
        rows=[]
        cell=raw.evaluate_file(acquire_asset(asset,cache_dir),asset,active_observations=rows if asset["asset_id"] in PINS else None)
        cell["active_fit"]=evaluate(cell,rows)
        cells.append(cell)
    keys=("clamp_pair_inventory","current_clamp_pairs","voltage_clamp_pairs","paired_samples","candidate_count")
    return {"dataset_id":"DANDI:000630","version":cohort["version"],"doi":cohort["doi"],
            "license":cohort["license"],"citation":version["citation"],"cells":cells,
            "totals":{"bytes":sum(a["bytes"] for a in cells),**{k:sum(a["source_inventory"][k] for a in cells) for k in keys},
                      "rejected_pairs":sum(sum(a["source_inventory"]["rejected_pair_counts"].values()) for a in cells)},
            "active_fit_policy":{"seed":model.SEED,"search_count":model.SEARCH_COUNT,
                                 "refine_count":model.REFINE_COUNT,"dt_ms":model.DT_MS,
                                 "cutoff_mV":model.THRESHOLD_MV,"weighting":"equal_current_level",
                                 "max_step_pA":250,"promotion":False},
            "limitations":["Within-cell heldout current levels, not donor-independent validation.",
                            "Point neuron models events and reset, not biological action potential shape.",
                            "No raw traces or patient metadata exported; no runtime model promotion."]}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache-dir",type=Path)
    p.add_argument("--output",type=Path,required=True)
    a=p.parse_args()
    if a.cache_dir:
        report=run(a.cache_dir)
    else:
        with tempfile.TemporaryDirectory(prefix="human-l1-active-") as d:
            report=run(Path(d))
    a.output.parent.mkdir(parents=True,exist_ok=True)
    a.output.write_text(json.dumps(report,indent=2,allow_nan=False)+"\n",encoding="utf-8")
    print(json.dumps({c["asset_id"]:c["active_fit"] for c in report["cells"]},indent=2,allow_nan=False))


if __name__=="__main__":
    main()
