"""Disclosed human L1 repeat-to-repeat variability; no model fitting."""
from __future__ import annotations

import argparse
from collections import defaultdict
from itertools import combinations
import json
from pathlib import Path
import tempfile

import numpy as np

from . import prospective_001625 as frozen
from .acquire import _require, _file_digest, acquire_asset

PINS=Path(__file__).with_name("l1_repeat_variability_pins.json")
SCOPE={
    "inward": (51382124349,17684210721,"d0ea5b43ebfda6bf61a73c90e6d35a590e2cfe3dc9aa7e84bc5e0739826d6f2a",
               "l1_prospective_inward_cohort.json",3,9,22,19,107354299),
    "dual": (51395255206,17688213319,"0977d31e360d96606bdf5c8fdcf6374c52b25769b8227850f3d0ea5cfca83ad7",
             "l1_dual_adaptation_cohort.json",4,6,13,8,213852145)
}


def group_accepted(records):
    groups=defaultdict(list)
    seen=set()
    for x in records:
        if x["status"]!="accepted":
            continue
        key=frozen.current_key(x["step_pA"])
        number=x["sweep_number"]
        count=x["observed_qualified_spikes"]
        _require(type(number) is int and number not in seen and type(count) is int and count>=0
                 and 0<key<=250000,"invalid accepted inventory")
        seen.add(number)
        groups[key].append({"sweep_number":number,"qualified_spikes":count})
    return [{"step_pA":key/1000,"observations":sorted(v,key=lambda x:x["sweep_number"])} for key,v in sorted(groups.items())]


def repeated_groups(cell):
    return [g for g in cell["accepted_groups"] if len(g["observations"])>=2]


def validate_pins(pins,cohort):
    _require(pins["role"]=="disclosed_repeat_variability_only" and set(pins["cohorts"])==set(SCOPE),"invalid disclosed pin scope")
    run,artifact,sha,manifest,nfiles,ngroups,nsweeps,npairs,nbytes=SCOPE[cohort]
    c=pins["cohorts"][cohort]
    _require((c["source_workflow_run"],c["source_artifact_id"],c["source_report_sha256"],c["manifest"])
             ==(run,artifact,sha,manifest),"source aggregate identity differs")
    source=json.loads(Path(__file__).with_name(manifest).read_text(encoding="utf-8"))
    _require(source["dataset_id"]=="000630" and source["version"]=="0.230915.2257"
             and [{k:x[k] for k in ("asset_id","bytes","sha256")} for x in c["cells"]]==source["assets"],
             "source asset scope differs")
    selected=[x for x in c["cells"] if repeated_groups(x)]
    groups=[g for x in selected for g in repeated_groups(x)]
    sizes=[len(g["observations"]) for g in groups]
    _require(len(selected)==nfiles and len(groups)==ngroups and sum(sizes)==nsweeps
             and sum(n*(n-1)//2 for n in sizes)==npairs
             and sum(x["bytes"] for x in selected)==c["planned_replay_bytes"]==nbytes,"repeat scope differs")
    return selected


def median_isi(spikes):
    return float(np.median(np.diff(spikes))) if len(spikes)>1 else None


def pair_metrics(a,b):
    _require(a.level_key==b.level_key and a.sweep_number<b.sweep_number,"nonmatching command group or order")
    _require(np.isfinite([a.holding_pA,b.holding_pA,a.initial_mV,b.initial_mV]).all(),"nonfinite model inputs")
    actual=np.asarray(a.spikes_ms); other=np.asarray(b.spikes_ms)
    _require(np.isfinite(actual).all() and np.isfinite(other).all()
             and np.all(np.diff(actual)>0) and np.all(np.diff(other)>0),"invalid observed events")
    holding=float(b.holding_pA-a.holding_pA)
    initial=float(b.initial_mV-a.initial_mV)
    # Model's effective constant input is holding + grouped step. Exact
    # scalar equality is NOT equality of the complete physical stimulus.
    exact=bool(a.holding_pA==b.holding_pA and a.initial_mV==b.initial_mV)
    near=abs(holding)<=1. and abs(initial)<=1.
    count_difference=abs(len(actual)-len(other))
    return {"sweep_a":a.sweep_number,"sweep_b":b.sweep_number,
            "count_a":len(actual),"count_b":len(other),"absolute_count_difference":count_difference,
            "first_event_signed_difference_ms":float(other[0]-actual[0]) if len(actual) and len(other) else None,
            "event_f1_5ms":frozen.m.event_f1(actual,other),
            "median_isi_a_ms":median_isi(actual),"median_isi_b_ms":median_isi(other),
            "holding_delta_pA":holding,"initial_voltage_delta_mV":initial,
            "exact_reduced_model_inputs":exact,"near_matched_model_inputs":near,
            "exact_input_pair_count_mae_lower_bound":count_difference/2 if exact else None,
            "both_silent":len(actual)==len(other)==0}


def inspect_file(path,cell):
    from pynwb import NWBHDF5IO
    _require(path.stat().st_size==cell["bytes"] and _file_digest(path)==cell["sha256"],"pinned raw integrity differs")
    with NWBHDF5IO(str(path),"r",load_namespaces=True) as io:
        _,_,_,active,rows=frozen.inspect_nwb(io.read())
    _require(group_accepted(active)==cell["accepted_groups"],"previous accepted inventory differs")
    by_id={o.sweep_number:o for o in rows}
    _require(len(by_id)==len(rows),"duplicate accepted observation")
    out=[]
    for g in repeated_groups(cell):
        obs=[]
        for x in g["observations"]:
            o=by_id[x["sweep_number"]]
            _require(o.level_key==frozen.current_key(g["step_pA"]) and len(o.spikes_ms)==x["qualified_spikes"],
                     "qualified repeat differs")
            obs.append(o)
        pairs=[pair_metrics(a,b) for a,b in combinations(obs,2)]
        counts=[len(o.spikes_ms) for o in obs]
        out.append({"step_pA":g["step_pA"],"observations":len(obs),"count_range":max(counts)-min(counts),
                    "count_sample_std":float(np.std(counts,ddof=1)),"pairs":pairs})
    return {"asset_id":cell["asset_id"],"bytes":cell["bytes"],"groups":out}


def aggregate(cells):
    groups=[g for c in cells for g in c["groups"]]
    pairs=[p for g in groups for p in g["pairs"]]
    def stats(rows):
        return {"pairs":len(rows),"mean_event_f1_5ms":float(np.mean([p["event_f1_5ms"] for p in rows])) if rows else None,
                "mean_abs_count_difference":float(np.mean([p["absolute_count_difference"] for p in rows])) if rows else None,
                "nonzero_count_difference_pairs":sum(p["absolute_count_difference"]>0 for p in rows),
                "both_silent_pairs":sum(p["both_silent"] for p in rows),
                "both_fired_pairs":sum(p["first_event_signed_difference_ms"] is not None for p in rows),
                "mean_abs_first_event_difference_ms":float(np.mean([abs(p["first_event_signed_difference_ms"])
                    for p in rows if p["first_event_signed_difference_ms"] is not None]))
                    if any(p["first_event_signed_difference_ms"] is not None for p in rows) else None}
    exact=[p for p in pairs if p["exact_reduced_model_inputs"]]
    near=[p for p in pairs if p["near_matched_model_inputs"]]
    return {"files_verified":len(cells),"replayed_bytes":sum(c["bytes"] for c in cells),
            "groups":len(groups),"observations":sum(g["observations"] for g in groups),
            "variable_count_groups":sum(g["count_range"]>0 for g in groups),
            "all_pairs":stats(pairs),"near_matched_pairs":stats(near),"exact_reduced_input_pairs":stats(exact),
            "exact_pair_mean_count_mae_lower_bound":float(np.mean([p["exact_input_pair_count_mae_lower_bound"] for p in exact])) if exact else None,
            "at_least_one_spike_pairs":stats([p for p in pairs if not p["both_silent"]])}


def run(cohort,cache_dir):
    pins=json.loads(PINS.read_text(encoding="utf-8"))
    selected=validate_pins(pins,cohort)
    cache_dir.mkdir(parents=True,exist_ok=True)
    cells=[]
    for c in selected:
        asset={k:c[k] for k in ("asset_id","bytes","sha256")}
        cells.append(inspect_file(acquire_asset(asset,cache_dir),c))
    summary=aggregate(cells)
    _,_,_,_,nfiles,ngroups,nsweeps,npairs,nbytes=SCOPE[cohort]
    _require((summary["files_verified"],summary["groups"],summary["observations"],summary["all_pairs"]["pairs"],summary["replayed_bytes"])
             ==(nfiles,ngroups,nsweeps,npairs,nbytes),"repeat result scope differs")
    return {"cohort":cohort,"source_workflow_run":pins["cohorts"][cohort]["source_workflow_run"],
            "optimizer_executed":False,"model_promotion":False,"summary":summary,"cells":cells,
            "limitations":["Previously disclosed accepted positive steps, not new generalization data.",
                           "Same grouped command and reduced-model inputs do not prove identical physical stimulus or latent state.",
                           "Pairwise repeat-as-predictor F1 is a descriptive benchmark, not a ceiling.",
                           "Exact-input pair count bound applies only to deterministic identical reduced-model inputs; pair-weighted, overlapping pairs are not independent."]}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cohort",choices=tuple(SCOPE),required=True)
    p.add_argument("--output",type=Path,required=True)
    a=p.parse_args()
    with tempfile.TemporaryDirectory(prefix="l1-repeat-variability-") as d:
        r=run(a.cohort,Path(d))
    a.output.parent.mkdir(parents=True,exist_ok=True)
    a.output.write_text(json.dumps(r,indent=2,allow_nan=False)+"\n",encoding="utf-8")
    print(json.dumps(r,indent=2,allow_nan=False))


if __name__=="__main__":
    main()
