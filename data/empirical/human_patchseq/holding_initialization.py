"""Research-only held-out comparison of AdEx pre-step holding initialization."""
from __future__ import annotations
import argparse
from collections import Counter
from itertools import combinations
import json
from pathlib import Path
import tempfile
import numpy as np

from . import calibrate_000142 as human
from . import l1_count_distribution_experiment as l1
from .acquire import _require, acquire_asset, _file_digest
from .calibrate_passive import evaluate_cell, current_key

m,v,p,raw=l1.m,l1.voltage,l1.prior,l1.raw
METHODS=("zero_adaptation","holding_balance")
DURATION=m.DURATION_MS


def repeat_diagnostic(rows):
    out=[]
    for key in sorted({r.level_key for r in rows}):
        group=[r for r in rows if r.level_key==key]
        for a,b in combinations(group,2):
            both=len(a.spikes_ms)>0 and len(b.spikes_ms)>0
            out.append({"step_pA":key/1000,"sweeps":[a.sweep_number,b.sweep_number],
                        "count_difference":abs(len(a.spikes_ms)-len(b.spikes_ms)),
                        "first_abs_ms":float(abs(a.spikes_ms[0]-b.spikes_ms[0])) if both else None,
                        "near_initial":abs(a.initial_mV-b.initial_mV)<=1 and abs(a.holding_pA-b.holding_pA)<=1,
                        "event_f1_5ms":m.event_f1(a.spikes_ms,b.spikes_ms)})
    return out


def scores(comparisons):
    # Right-censored time-to-first-event is 1000 ms for nonfiring;
    # report presence errors separately and retain original strict metric.
    groups=sorted({r["step_pA"] for r in comparisons})
    def avg(metric):
        return float(np.mean([np.mean([r[metric] for r in comparisons if r["step_pA"]==k]) for k in groups]))
    both=[r["first_spike_abs_error_ms"] for r in comparisons if r["first_spike_abs_error_ms"] is not None]
    return {"sweeps":len(comparisons),
            "missed_firing":sum(r["actual_spike_count"]>0 and r["predicted_spike_count"]==0 for r in comparisons),
            "false_firing":sum(r["actual_spike_count"]==0 and r["predicted_spike_count"]>0 for r in comparisons),
            "both_fired":len(both),"conditional_latency_mae_ms":float(np.mean(both)) if both else None,
            "count_mae":avg("count_absolute_error"),"event_f1":avg("event_f1_5ms"),
            "censored_latency_mae_ms":avg("censored_latency_error_ms"),
            "voltage_rmse_mV":avg("subthreshold_rmse_mV") if all(r["subthreshold_rmse_mV"] is not None for r in comparisons) else None}


def compare(fit,held,passive,steady):
    result=m.compare(fit,held,passive=passive,steady_holding=steady)
    # Extract predicted first times with inputs only; outcomes only in scoring.
    from types import SimpleNamespace
    inputs=[SimpleNamespace(level_key=r.level_key,holding_pA=r.holding_pA,initial_mV=r.initial_mV) for r in held]
    counts,first,*_=m.simulate(np.asarray(fit)[None,:],inputs,passive=passive,steady_holding=steady)
    for j,(r,o) in enumerate(zip(result,held)):
        _require(r["predicted_spike_count"]==int(counts[0,j]),"prediction and comparison mismatch")
        pred=float(first[0,j]) if np.isfinite(first[0,j]) else None
        actual=float(o.spikes_ms[0]) if len(o.spikes_ms) else None
        r.update({"observed_first_ms":actual,"predicted_first_ms":pred,
                  "censored_latency_error_ms":abs((DURATION if actual is None else actual)-(DURATION if pred is None else pred))})
    return result


def evaluate(cell,rows):
    pre=cell["active_preflight"]
    diagnostics=repeat_diagnostic(rows)
    if pre["status"]!="eligible_for_separate_active_fit_not_fitted":
        return {"status":pre["status"],"repeat_pairs":diagnostics}
    passive=tuple(cell["passive"]["fit"][k] for k in p.PASSIVE_KEYS)
    train_keys=tuple(current_key(k) for k in pre["split_levels_pA"]["train"])
    held_keys=tuple(current_key(k) for k in pre["split_levels_pA"]["heldout"])
    train=sorted([r for r in rows if r.level_key in train_keys],key=lambda r:(r.level_key,r.sweep_number))
    held=sorted([r for r in rows if r.level_key in held_keys],key=lambda r:(r.level_key,r.sweep_number))
    _require(len(train)+len(held)==len(rows) and len({r.sweep_number for r in rows})==len(rows)
             and not set(train_keys)&set(held_keys)
             and tuple(sorted({r.level_key for r in train}))==train_keys
             and tuple(sorted({r.level_key for r in held}))==held_keys,"locked observation split differs")
    lattice=np.arange(0,m.N_STEPS,v.SAMPLE_STRIDE)*m.DT_MS
    if len(train_keys)<3 or any(v.training_voltage_mask(r,lattice).mean()<.5 for r in train):
        return {"status":"insufficient_locked_training","repeat_pairs":diagnostics}
    fits={}
    for method,steady in zip(METHODS,(False,True)):
        fits[method]=v.fit_voltage(train,train_levels=train_keys,passive=passive,steady_holding=steady)
    out={}
    for method,steady in zip(METHODS,(False,True)):
        fit,loss,default_loss=fits[method]
        comp=compare(fit,held,passive,steady)
        criteria=[p.acceptance(r) for r in comp]
        out[method]={"parameters":dict(zip(m.NAMES,map(float,fit))),"training_loss":loss,
                     "default_training_loss":default_loss,"bound_touched":bool(np.any(fit-m.LOW<1e-6) or np.any(m.HIGH-fit<1e-6)),
                     "heldout":comp,"strict_sweep_criteria":criteria,"scores":scores(comp)}
    return {"status":"compared","train_levels_pA":[k/1000 for k in train_keys],
            "heldout_levels_pA":[k/1000 for k in held_keys],"train_sweeps":len(train),"heldout_sweeps":len(held),
            "repeat_pairs":diagnostics,"methods":out}


def run(scope,cache):
    from pynwb import NWBHDF5IO
    if scope=="000142":
        pins=human.source.resolve_manifest()
        expected=human.validate_qc(pins,json.loads(human.QC.read_text(encoding="utf-8")))
    elif scope=="000630":
        pins=l1.resolve_manifest()
        expected=[None]*len(pins["assets"])
    else:
        raise ValueError("unexpected cohort")
    cache.mkdir(parents=True,exist_ok=True)
    cells=[]
    for asset,old in zip(pins["assets"],expected):
        path=acquire_asset(asset,cache)
        _require(path.stat().st_size==asset["bytes"] and _file_digest(path)==asset["sha256"],"source pins differ")
        with NWBHDF5IO(str(path),"r",load_namespaces=True) as io:
            inventory,negative,positive,active,rows=l1.frozen.inspect_nwb(io.read())
        if old is not None:
            human.verify_source_inventory(old["source_inventory"],inventory)
        passive=evaluate_cell(asset,negative,positive)
        cell={**asset,"source_status":"verified","source_inventory":inventory,"passive":passive,
              "active_preflight":raw.active_preflight(active,passive["status"])}
        cell["comparison"]=evaluate(cell,rows)
        cells.append(cell)
        print(asset["asset_id"][:8],cell["comparison"]["status"],flush=True)
    _require(len(cells)==len(pins["assets"]),"incomplete cohort")
    return {"dataset_id":"DANDI:"+scope,"version":pins["version"],"cells":cells,
            "summary":{"files":len(cells),"bytes":sum(c["bytes"] for c in cells),
                       "statuses":dict(Counter(c["comparison"]["status"] for c in cells)),
                       "model_promotion":False},
            "policy":{"dt_ms":m.DT_MS,"same_seed":m.SEED,"same_search_count":m.SEARCH_COUNT,
                      "same_refine_count":m.REFINE_COUNT,"heldout_fit":False,"new_parameters":0,
                      "observed_pre_step_inputs_only":True,"previously_disclosed_cohorts":True},
            "limitations":["No intrinsic-noise or donor-transfer claim; prior outcomes disclosed.",
                           "Balance assumes approximately stationary pre-step voltage; inferred adaptation is not measured.",
                           "Right-censored latency, presence errors and original strict criteria reported separately.",
                           "No runtime change, threshold relaxation or model promotion."]}


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--scope",choices=("000142","000630"),required=True)
    parser.add_argument("--output",type=Path,required=True)
    args=parser.parse_args()
    with tempfile.TemporaryDirectory(prefix="holding-initialization-") as tmp:
        result=run(args.scope,Path(tmp))
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(result,indent=2,allow_nan=False)+"\n",encoding="utf-8")
    print(json.dumps({"dataset_id":result["dataset_id"],"summary":result["summary"],"cells":[
        {"asset_id":c["asset_id"],"comparison":c["comparison"]} for c in result["cells"]]},indent=2,allow_nan=False))


if __name__=="__main__":
    main()
