"""No-fit diagnosis of the eleven already disclosed 000630 holdout sweeps."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import tempfile

import numpy as np

from . import prospective_001625 as frozen
from . import l1_prospective_inward as source
from .acquire import _require, _file_digest, acquire_asset

PINS = Path(__file__).with_name("l1_prospective_diagnostic_pins.json")
MODELS = ("voltage_adex","persistent_inward_adex")
m = frozen.m
inward = frozen.inward


def validate_pins(pins):
    original = json.loads(source.COHORT.read_text(encoding="utf-8"))
    assets = original["assets"][1:]
    _require(pins["dataset_id"]=="DANDI:000630" and pins["version"]==original["version"]
             and pins["source_workflow_run"]==51382124349 and pins["source_artifact_id"]==17684210721
             and pins["source_report_sha256"]=="d0ea5b43ebfda6bf61a73c90e6d35a590e2cfe3dc9aa7e84bc5e0739826d6f2a"
             and pins["role"]=="disclosed_holdout_diagnosis_only","source diagnostic identity differs")
    cells=pins["cells"]
    _require([{k:c[k] for k in ("asset_id","bytes","sha256")} for c in cells]==assets
             and sum(c["bytes"] for c in cells)==169422091
             and sum(c["heldout_sweeps"] for c in cells)==11,"diagnostic cohort changed")
    for c in cells:
        _require(set(c["models"])==set(MODELS)
                 and set(c["frozen_passive"])==set(frozen.prior.PASSIVE_KEYS)
                 and set(c["train_levels_pA"]).isdisjoint(c["heldout_levels_pA"]),"invalid frozen cell metadata")
        for name, names, low, high in ((MODELS[0],m.NAMES,m.LOW,m.HIGH),(MODELS[1],inward.NAMES,inward.LOW,inward.HIGH)):
            p=c["models"][name]["parameters"]
            _require(set(p)==set(names) and np.isfinite([p[k] for k in names]).all()
                     and np.all([p[k] for k in names]>=low) and np.all([p[k] for k in names]<=high),"invalid frozen fit")
            comp=c["models"][name]["prior_comparisons"]
            _require(len(comp)==c["heldout_sweeps"] and len({x["sweep_number"] for x in comp})==len(comp)
                     and set(x["step_pA"] for x in comp)==set(c["heldout_levels_pA"]),"invalid frozen heldout observations")


def matched_events(actual,predicted):
    """Same chronological 5-ms matching as the original acceptance score."""
    i=j=0
    differences=[]
    while i<len(actual) and j<len(predicted):
        dt=predicted[j]-actual[i]
        if abs(dt)<=5.:
            differences.append(float(dt)); i+=1; j+=1
        elif dt>0:
            i+=1
        else:
            j+=1
    return differences,len(actual)-len(differences),len(predicted)-len(differences)


def statistic(x):
    return {"count":len(x),"mean":float(np.mean(x)) if len(x) else None,
            "median":float(np.median(x)) if len(x) else None}


def intervals(events):
    values=np.diff(events)
    half=len(values)//2
    return {"isi_ms":statistic(values),
            "early_isi_ms":statistic(values[:half]) if half else statistic([]),
            "late_isi_ms":statistic(values[-half:]) if half else statistic([])}


def residual_region(delta,mask):
    return {"samples":int(mask.sum()),"mean_signed_mV":float(np.mean(delta[mask])) if mask.any() else None,
            "rmse_mV":float(np.sqrt(np.mean(delta[mask]**2))) if mask.any() else None}


def diagnose_observation(o,trace,event_array):
    actual=np.asarray(o.spikes_ms)
    predicted=(np.flatnonzero(event_array)+1)*m.DT_MS
    _require(np.isfinite(trace).all(),"nonfinite replay trace")
    matches,misses,extras=matched_events(actual,predicted)
    lattice=np.arange(len(trace))*m.DT_MS
    times=o.sample_times_ms
    reconstructed=np.interp(times,lattice,trace)
    delta=reconstructed-o.response_mV
    # Observed-only exclusion: identical mask for both models, unlike the
    # model-dependent acceptance mask. Predicted reset effects remain.
    observed_mask=np.ones(len(times),dtype=bool)
    for t in actual:
        observed_mask &= np.abs(times-t)>m.SPIKE_MASK_MS
    if len(actual):
        before=observed_mask & (times<actual[0])
        indices=np.searchsorted(actual,times,side="right")-1
        since=times-actual[np.maximum(indices,0)]
        recovery=observed_mask & (indices>=0) & (since<=10.)
    else:
        before=observed_mask.copy()
        recovery=np.zeros(len(times),dtype=bool)
    other=observed_mask & ~before & ~recovery
    f1=2*len(matches)/(len(actual)+len(predicted)) if len(actual)+len(predicted) else 1.
    # Original candidate-dependent mask only to verify exact earlier outcome.
    acceptance_mask=observed_mask.copy()
    for t in predicted:
        acceptance_mask &= np.abs(times-t)>m.SPIKE_MASK_MS
    signed_first=float(predicted[0]-actual[0]) if len(actual) and len(predicted) else None
    prior={"step_pA":o.level_key/1000,"sweep_number":o.sweep_number,"actual_spike_count":len(actual),
           "predicted_spike_count":len(predicted),"count_absolute_error":abs(len(actual)-len(predicted)),
           "first_spike_abs_error_ms":abs(signed_first) if signed_first is not None else None,
           "event_f1_5ms":f1,"subthreshold_rmse_mV":residual_region(delta,acceptance_mask)["rmse_mV"],
           "subthreshold_coverage":float(acceptance_mask.mean())}
    return prior,{"signed_first_spike_error_ms":signed_first,
                  "matched_events":len(matches),"missed_events":misses,"extra_events":extras,
                  "matched_signed_error_ms":statistic(matches),
                  "actual_intervals":intervals(actual),"predicted_intervals":intervals(predicted),
                  "actual_quarter_counts":np.histogram(actual,bins=[0,250,500,750,1000])[0].tolist(),
                  "predicted_quarter_counts":np.histogram(predicted,bins=[0,250,500,750,1000])[0].tolist(),
                  "observed_only_voltage":{"all":residual_region(delta,observed_mask),
                                           "before_first_event":residual_region(delta,before),
                                           "2_to_10ms_after_observed_event":residual_region(delta,recovery),
                                           "other_non_event":residual_region(delta,other)}}


def verify_reference(got,expected):
    _require(got.keys()==expected.keys(),"reference fields differ")
    for k,x in got.items():
        y=expected[k]
        if isinstance(x,float) and isinstance(y,(float,int)):
            _require(np.isclose(x,y,rtol=1e-8,atol=1e-8),f"frozen replay mismatch: {k}")
        else:
            _require(x==y,f"frozen replay mismatch: {k}")


def diagnose_cell(path,cell):
    from pynwb import NWBHDF5IO
    _require(path.stat().st_size==cell["bytes"] and _file_digest(path)==cell["sha256"],"pinned raw integrity differs")
    with NWBHDF5IO(str(path),"r",load_namespaces=True) as io:
        _,_,_,active,observations=frozen.inspect_nwb(io.read())
    pre=frozen.raw.active_preflight(active,"exploratory_criteria_pass")
    _require(pre["status"]=="eligible_for_separate_active_fit_not_fitted"
             and pre["split_levels_pA"]["train"]==cell["train_levels_pA"]
             and pre["split_levels_pA"]["heldout"]==cell["heldout_levels_pA"],"locked preflight differs")
    keys={frozen.current_key(x) for x in cell["heldout_levels_pA"]}
    rows=sorted((o for o in observations if o.level_key in keys),key=lambda o:(o.level_key,o.sweep_number))
    _require(len(rows)==cell["heldout_sweeps"],"heldout sweep inventory differs")
    passive=tuple(cell["frozen_passive"][k] for k in frozen.prior.PASSIVE_KEYS)
    output={}
    for name, mod in ((MODELS[0],m),(MODELS[1],inward)):
        pin=cell["models"][name]
        params=np.array([pin["parameters"][k] for k in mod.NAMES])
        _,_,_,trace,events=mod.simulate(params[None,:],rows,record=True,passive=passive)
        diagnostics=[]
        for j,(o,expected) in enumerate(zip(rows,pin["prior_comparisons"])):
            result,diag=diagnose_observation(o,trace[:,0,j],events[:,0,j])
            verify_reference(result,expected)
            diagnostics.append({"prior_comparison":result,**diag})
        output[name]=diagnostics
    return {"asset_id":cell["asset_id"],"heldout_sweeps":len(rows),"models":output}


def run(cache_dir):
    pins=json.loads(PINS.read_text(encoding="utf-8"))
    validate_pins(pins)
    cache_dir.mkdir(parents=True,exist_ok=True)
    cells=[]
    for c in pins["cells"]:
        asset={k:c[k] for k in ("asset_id","bytes","sha256")}
        cells.append(diagnose_cell(acquire_asset(asset,cache_dir),c))
    return {"source_workflow_run":pins["source_workflow_run"],"source_artifact_id":pins["source_artifact_id"],
            "files_verified":len(cells),"heldout_sweeps":sum(c["heldout_sweeps"] for c in cells),
            "optimizer_executed":False,"model_promotion":False,"cells":cells,
            "limitations":["Already disclosed heldout traces only; diagnostic, not fresh validation.",
                           "Chronological five-ms matching is unchanged, observed-only voltage regions are diagnostic.",
                           "No fitted parameters changed; residuals do not identify a particular mechanism."]}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output",type=Path,required=True)
    a=p.parse_args()
    with tempfile.TemporaryDirectory(prefix="l1-timing-diagnosis-") as d:
        r=run(Path(d))
    a.output.parent.mkdir(parents=True,exist_ok=True)
    a.output.write_text(json.dumps(r,indent=2,allow_nan=False)+"\n",encoding="utf-8")
    print(json.dumps(r,indent=2,allow_nan=False))


if __name__=="__main__":
    main()
