"""Research-only training rheobase bracket weighting; frozen disclosed cohorts."""
from __future__ import annotations
import argparse
from collections import defaultdict
import json
from pathlib import Path
import tempfile
import numpy as np

from . import holding_initialization as h
from . import calibrate_000142 as human
from . import l1_count_distribution_experiment as l1
from .acquire import _require, acquire_asset, _file_digest
from .calibrate_passive import evaluate_cell, current_key

HERE=Path(__file__).parent
BRACKET_WEIGHT=4.


def bracket_weights(rows,train_levels):
    _require(rows and set(r.level_key for r in rows)==set(train_levels),"unexpected training levels")
    groups=defaultdict(list)
    for r in rows: groups[r.level_key].append(len(r.spikes_ms)>0)
    silent=[k for k in groups if not any(groups[k])]
    firing=[k for k in groups if all(groups[k])]
    if not silent or not firing or max(silent)>=min(firing):
        return None
    low,high=max(silent),min(firing)
    weights={k:BRACKET_WEIGHT if k in (low,high) else 1. for k in train_levels}
    return low,high,weights


def inventory(rows):
    return sorted([{"step_pA":r.level_key/1000,"sweep_number":r.sweep_number,"observed_count":len(r.spikes_ms)} for r in rows],
                  key=lambda r:(r["step_pA"],r["sweep_number"]))


def fit_candidate(rows,pre,passive,prior_counts,prior):
    train_keys=tuple(current_key(k) for k in pre["split_levels_pA"]["train"])
    held_keys=tuple(current_key(k) for k in pre["split_levels_pA"]["heldout"])
    train=sorted([r for r in rows if r.level_key in train_keys],key=lambda r:(r.level_key,r.sweep_number))
    held=sorted([r for r in rows if r.level_key in held_keys],key=lambda r:(r.level_key,r.sweep_number))
    _require(len(train)+len(held)==len(rows) and len({r.sweep_number for r in rows})==len(rows)
             and not set(train_keys)&set(held_keys)
             and tuple(sorted({r.level_key for r in train}))==train_keys
             and tuple(sorted({r.level_key for r in held}))==held_keys,"locked split differs")
    _require(inventory(train)==[{k:x[k] for k in ("step_pA","sweep_number","observed_count")} for x in prior_counts["train"]],
             "training inventory differs")
    bracket=bracket_weights(train,train_keys)
    if bracket is None:
        return {"status":"training_bracket_unavailable"}
    low,high,weights=bracket
    # Only training outcomes decide weights. Fit is frozen before heldout scoring.
    fit,loss,default=h.v.fit_voltage(train,train_levels=train_keys,passive=passive,level_weights=weights)
    _require(inventory(held)==prior_counts["held"],"heldout inventory differs")
    baseline=prior["methods"]["zero_adaptation"]
    heldout=h.compare(fit,held,passive,False)
    old=baseline["heldout"]
    _require([(r["step_pA"],r["sweep_number"],r["actual_spike_count"],r["observed_first_ms"]) for r in heldout]==
             [(r["step_pA"],r["sweep_number"],r["actual_spike_count"],r["observed_first_ms"]) for r in old],"frozen heldout evidence differs")
    return {"status":"compared","train_bracket_pA":[low/1000,high/1000],
            "train_weights":{str(k/1000):w for k,w in weights.items()},
            "heldout_inside_bracket":all(low<r.level_key<high for r in held),
            "parameters":dict(zip(h.m.NAMES,map(float,fit))),"training_loss":loss,"default_training_loss":default,
            "bound_touched":bool(np.any(fit-h.m.LOW<1e-6) or np.any(h.m.HIGH-fit<1e-6)),
            "frozen_baseline":baseline["scores"],"candidate":h.scores(heldout),
            "candidate_heldout":heldout,"strict_sweep_criteria":[h.p.acceptance(r) for r in heldout]}


def run(scope,cache):
    from pynwb import NWBHDF5IO
    prior=json.loads((HERE/("holding_initialization_"+scope+"_qc.json")).read_text(encoding="utf-8"))
    counts=json.loads((HERE/"rheobase_prior_counts.json").read_text(encoding="utf-8"))["records"]
    eligible={c["asset_id"]:c["comparison"] for c in prior["cells"] if c["comparison"]["status"]=="compared"}
    if scope=="000142":
        pins=human.source.resolve_manifest()
        old=human.validate_qc(pins,json.loads(human.QC.read_text(encoding="utf-8")))
        expected={r["asset_id"]:r for r in old}
    else:
        _require(scope=="000630","unexpected scope")
        pins=l1.resolve_manifest()
        expected={}
    _require([a["asset_id"] for a in pins["assets"]]==[c["asset_id"] for c in prior["cells"]],"cohort identity differs")
    by_id={r["asset_id"]:r for r in counts if r["dataset"]==scope}
    _require(set(by_id)==set(eligible),"eligible prior coverage differs")
    cache.mkdir(parents=True,exist_ok=True)
    results=[]
    for asset in pins["assets"]:
        aid=asset["asset_id"]
        old_status=next(c["comparison"]["status"] for c in prior["cells"] if c["asset_id"]==aid)
        if aid not in eligible:
            results.append({"asset_id":aid,"prior_status":old_status,"status":"not_reacquired_prior_ineligible"})
            continue
        path=acquire_asset(asset,cache)
        _require(path.stat().st_size==asset["bytes"] and _file_digest(path)==asset["sha256"],"source pin mismatch")
        with NWBHDF5IO(str(path),"r",load_namespaces=True) as io:
            inv,negative,positive,active,rows=l1.frozen.inspect_nwb(io.read())
        if aid in expected: human.verify_source_inventory(expected[aid]["source_inventory"],inv)
        passive=evaluate_cell(asset,negative,positive)
        pre=l1.raw.active_preflight(active,passive["status"])
        _require(pre["status"]=="eligible_for_separate_active_fit_not_fitted","prior eligibility differs")
        state=tuple(passive["fit"][k] for k in h.p.PASSIVE_KEYS)
        results.append({**asset,"prior_status":old_status,**fit_candidate(rows,pre,state,by_id[aid],eligible[aid])})
    return {"dataset_id":"DANDI:"+scope,"prior_inventory":len(prior["cells"]),"reacquired_files":len(eligible),
            "bytes":sum(r.get("bytes",0) for r in results),"cells":results,
            "policy":{"model_promotion":False,"heldout_fit":False,"weight":BRACKET_WEIGHT,"same_parameter_bounds":True,
                      "disclosed_prior_cohort":True},"limitations":["Eligibility-based reacquisition; not new data or blinded validation.",
                      "Rheobase bracket is nominal current, not a uniquely identified threshold; no monotonicity beyond observed levels.",
                      "Weighted objective is exploratory, unchanged acceptance thresholds; no runtime promotion."]}


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--scope",required=True,choices=("000142","000630"))
    p.add_argument("--output",type=Path,required=True)
    args=p.parse_args()
    with tempfile.TemporaryDirectory(prefix="human-rheobase-weighted-") as tmp:
        result=run(args.scope,Path(tmp))
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")
    print(json.dumps(result,indent=2,allow_nan=False))


if __name__=="__main__":
    main()
