"""Exploratory human per-cell passive fitting with held-out current LEVELS.

The four pilot cells were already examined for protocol development. No
independent donor generalization, AdEx spike-model fit, or model promotion
is asserted. Fit on predeclared native-time features; score every retained
holdout trace at its original sampling rate.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from dataclasses import dataclass
import json
import math
from pathlib import Path
import tempfile

import numpy as np

from .acquire import (COHORT, HUMAN_SPECIES, _file_digest, _require, _series_by_sweep,
                      acquire_asset, paired_arrays, resolve_release, square_main_pulse)

# Engineering bounds/prior and acceptance thresholds, not empirical norms.
DEFAULT = (200., 10., -65.)  # C pF, gL nS, EL mV (existing AdEx passive defaults)
LOWER = (10., .1, -120.)
UPPER = (1000., 100., -30.)
STEP_FEATURE_MS = (0., .5, 1., 2., 5., 10., 20., 50., 100., 200., 500., 900., 999.)
RECOVERY_FEATURE_MS = (0., 1., 2., 5., 10., 20., 50., 99.)
BASELINE_DRIFT_MAX_MV = 2.
SPIKE_THRESHOLD_MV = -20.
MAX_LEVEL_RMSE_MV = 5.
MIN_LEVEL_IMPROVEMENT = .10


def current_key(delta_pA):
    """Group equivalent commands to milli-pA; no response-based split."""
    _require(math.isfinite(delta_pA),"nonfinite current level")
    return int(round(delta_pA*1000))


def negative_level_split(levels):
    ordered=sorted(set(x for x in levels if x<0))
    if len(ordered)<3:
        return {"train":[],"heldout":[],"unassigned":ordered}
    # Interior ranks 1,4,..., never the largest/smallest level. All repeats
    # remain in the same role, even if an individual sweep is later rejected.
    held=[x for i,x in enumerate(ordered) if i%3==1 and i<len(ordered)-1]
    return {"train":[x for x in ordered if x not in held],"heldout":held,"unassigned":[]}


@dataclass
class Observation:
    sweep_number: int
    level_key: int
    step_pA: float
    holding_pA: float
    rate_hz: float
    duration_ms: float
    baseline_mV: float
    initial_mV: float
    native_response_mV: np.ndarray  # whole main pulse and 100 ms recovery


def inspect_observation(response_mV, current_pA, rate, pulse, sweep_number):
    a,b=pulse["start_sample"],pulse["end_sample_exclusive"]
    quiet=math.ceil(.100*rate)
    _require(a>=quiet and b+quiet<=len(response_mV),"missing candidate baseline/recovery")
    pre=response_mV[a-quiet:a]
    initial=float(np.median(pre[-max(1,math.ceil(.005*rate)):]))
    baseline=float(np.median(pre))
    drift=abs(float(np.median(pre[:quiet//2]))-float(np.median(pre[quiet//2:])))
    observed=response_mV[a:b+quiet].copy()
    holding=float(np.median(current_pA[a-quiet:a]))
    step=float(np.median(current_pA[a:b]))-holding
    _require(abs(step-pulse["step_pA"])<=1.,"candidate current disagrees with measured window")
    o=Observation(sweep_number,current_key(pulse["step_pA"]),step,holding,rate,
                  1000*(b-a)/rate,baseline,initial,observed)
    if drift>BASELINE_DRIFT_MAX_MV:
        return o,"unstable_voltage_baseline"
    if np.max(pre)>=SPIKE_THRESHOLD_MV or np.max(observed)>=SPIKE_THRESHOLD_MV:
        return o,"suprathreshold_voltage_in_passive_window"
    return o,"accepted"


def passive_prediction(parameters, observation, times_ms):
    """Analytic constant-current RC solution, with measured pre-step V0.

    I_hold is retained explicitly both during and after the measured
    step. Prediction starts at the observed pre-step initial voltage,
    but the fitted resting potential and equilibrium are never derived
    from held-out trace voltage.
    """
    c,g,el=parameters
    _require(all(math.isfinite(float(v)) for v in parameters) and c>0 and g>0,
             "invalid passive parameters")
    tau=c/g
    t=np.asarray(times_ms,dtype=np.float64)
    _require(np.all(np.isfinite(t)) and np.all(t>=0),"invalid relative time")
    rest=el+observation.holding_pA/g
    main=rest+observation.step_pA/g
    v_end=main+(observation.initial_mV-main)*np.exp(-observation.duration_ms/tau)
    on=main+(observation.initial_mV-main)*np.exp(-np.minimum(t,observation.duration_ms)/tau)
    off=rest+(v_end-rest)*np.exp(-np.maximum(t-observation.duration_ms,0.)/tau)
    return np.where(t<observation.duration_ms,on,off)


def _features(o):
    # Pick declared physical times at their nearest native sample.
    # No interpolation/downsampling of spike data, no synthetic sample times.
    times=[t for t in STEP_FEATURE_MS if t<o.duration_ms]
    times.extend(o.duration_ms+t for t in RECOVERY_FEATURE_MS)
    indices=np.unique(np.rint(np.asarray(times)*o.rate_hz/1000).astype(np.int64))
    indices=indices[indices<len(o.native_response_mV)]
    return indices*1000/o.rate_hz,o.native_response_mV[indices]


def _residual(parameters, grouped):
    _,g,el=parameters
    parts=[]
    for rows in grouped.values():
        for o,t,y in rows:
            model=passive_prediction(parameters,o,t)
            equilibrium=el+o.holding_pA/g
            # Equal total weight per current level, including repeats.
            parts.append(np.r_[model-y,equilibrium-o.baseline_mV]/
                         np.sqrt(len(rows)*(len(y)+1)))
    return np.concatenate(parts)


def fit_passive(training):
    from scipy.optimize import least_squares
    grouped=defaultdict(list)
    for o in training:
        t,y=_features(o)
        grouped[o.level_key].append((o,t,y))
    _require(len(grouped)>=2,"need two distinct negative train levels")
    result=least_squares(_residual,DEFAULT,bounds=(LOWER,UPPER),args=(grouped,),
                         loss="soft_l1",f_scale=1.,max_nfev=200)
    _require(np.isfinite(result.x).all(),"nonfinite fitted estimate")
    c,g,el=[float(x) for x in result.x]
    return {"capacitance_pF":c,"leak_conductance_nS":g,"resting_potential_mV":el,
            "tau_ms":c/g,"optimizer_success":bool(result.success),
            "optimizer_evaluations":int(result.nfev),
            "bound_touched":bool(np.any(result.active_mask!=0))}


def score(parameters,rows):
    # Full native main + 100 ms recovery for every retained sweep;
    # each held-out current level is reported and weighted equally.
    by_level=defaultdict(list)
    for o in rows:
        times=np.arange(len(o.native_response_mV),dtype=np.float64)*1000/o.rate_hz
        prediction=passive_prediction(parameters,o,times)
        err=prediction-o.native_response_mV
        _require(np.isfinite(err).all(),"nonfinite model response")
        g,el=parameters[1:]
        by_level[o.level_key].append({
            "sweep_number":o.sweep_number,
            "rmse_mV":float(np.sqrt(np.mean(err*err))),
            "baseline_equilibrium_abs_error_mV":abs(el+o.holding_pA/g-o.baseline_mV),
            "samples":len(times)})
    levels=[]
    for key,results in sorted(by_level.items()):
        levels.append({"step_pA":key/1000,"sweep_count":len(results),
                       "mean_rmse_mV":float(np.mean([r["rmse_mV"] for r in results])),
                       "mean_baseline_error_mV":float(np.mean([r["baseline_equilibrium_abs_error_mV"] for r in results])),
                       "sweeps":results})
    return {"levels":levels,"level_balanced_mean_rmse_mV":float(np.mean(
        [r["mean_rmse_mV"] for r in levels])) if levels else None}


def positive_crossings(response,rate,pulse):
    # Putative threshold crossings for planning later AdEx fits only.
    # Native samples, 1 ms minimum separation; not a validated spike detector.
    x=response[pulse["start_sample"]:pulse["end_sample_exclusive"]]
    indices=np.flatnonzero((x[:-1]<SPIKE_THRESHOLD_MV)&(x[1:]>=SPIKE_THRESHOLD_MV))+1
    selected=[]
    for i in indices:
        if not selected or i-selected[-1]>=math.ceil(.001*rate):
            selected.append(int(i))
    return {"threshold_crossings":len(selected),
            "first_crossing_ms":selected[0]*1000/rate if selected else None}


def read_cell(path,asset):
    from pynwb import NWBHDF5IO
    _require(path.stat().st_size==asset["bytes"] and _file_digest(path)==asset["sha256"],
             "pinned source mismatch")
    negative=[]
    positive=[]
    with NWBHDF5IO(str(path),"r",load_namespaces=True) as io:
        nwb=io.read()
        _require(nwb.subject is not None and nwb.subject.species in HUMAN_SPECIES,
                 "expected human source")
        responses=_series_by_sweep(list(nwb.acquisition.values()))
        stimuli=_series_by_sweep(list(nwb.stimulus.values()))
        _require(responses.keys()==stimuli.keys(),"unpaired source sweep")
        for number in sorted(responses):
            v,i,rate,kind=paired_arrays(responses[number],stimuli[number])
            if kind!="CurrentClampSeries":
                continue
            v=v*1e3
            i=i*1e12
            _require(np.isfinite(v).all() and np.isfinite(i).all(),"nonfinite physical-unit values")
            pulse=square_main_pulse(i,rate)
            if pulse["status"]!="candidate":
                continue
            key=current_key(pulse["step_pA"])
            if key<0:
                negative.append(inspect_observation(v,i,rate,pulse,number))
            elif key>0:
                positive.append({"sweep_number":number,"step_pA":key/1000,
                                 **positive_crossings(v,rate,pulse)})
    return negative,positive


def evaluate_cell(asset,negative,positive):
    # Split only from waveform-derived command levels, before deciding
    # which responses meet passive quality criteria.
    split=negative_level_split([o.level_key for o,r in negative])
    report={"asset_id":asset["asset_id"],
            "split_levels_pA":{k:[x/1000 for x in values] for k,values in split.items()},
            "negative_sweep_count":len(negative),"positive_sweep_characterization":positive,
            "quality_rejection_counts":dict(Counter(r for _,r in negative if r!="accepted")),
            "excluded_sweeps":[{"sweep_number":o.sweep_number,"step_pA":o.level_key/1000,"reason":r}
                               for o,r in negative if r!="accepted"]}
    if not split["heldout"]:
        return {**report,"status":"insufficient_distinct_negative_levels"}
    train=[o for o,r in negative if r=="accepted" and o.level_key in split["train"]]
    held=[o for o,r in negative if r=="accepted" and o.level_key in split["heldout"]]
    report["train_sweeps"]=len(train)
    report["heldout_sweeps"]=len(held)
    report["heldout_missing_levels_pA"]=[k/1000 for k in split["heldout"]
                                        if k not in {o.level_key for o in held}]
    if len({o.level_key for o in train})<2 or not held:
        return {**report,"status":"insufficient_quality_after_locked_split"}
    fit=fit_passive(train)
    params=tuple(fit[k] for k in ("capacitance_pF","leak_conductance_nS","resting_potential_mV"))
    train_score=score(params,train)
    default_score=score(DEFAULT,held)
    fitted_score=score(params,held)
    checks=[]
    for a,b in zip(default_score["levels"],fitted_score["levels"]):
        _require(a["step_pA"]==b["step_pA"],"heldout level mismatch")
        rmse,baseline=b["mean_rmse_mV"],a["mean_rmse_mV"]
        improvement=(baseline-rmse)/baseline if baseline>0 else None
        checks.append({"step_pA":b["step_pA"],"relative_improvement":improvement,
                       "pass":improvement is not None and improvement>=MIN_LEVEL_IMPROVEMENT
                       and rmse<=MAX_LEVEL_RMSE_MV})
    passed=(fit["optimizer_success"] and not fit["bound_touched"]
            and not report["heldout_missing_levels_pA"] and all(x["pass"] for x in checks))
    return {**report,"status":"exploratory_criteria_pass" if passed else "exploratory_criteria_fail",
            "fit":fit,"train_score":train_score,"heldout_default":default_score,
            "heldout_fitted":fitted_score,"heldout_checks":checks}


def run(cache_dir):
    cohort=json.loads(COHORT.read_text(encoding="utf-8"))
    version=resolve_release(cohort)
    cache_dir.mkdir(parents=True,exist_ok=True)
    cells=[]
    for asset in cohort["assets"]:
        path=acquire_asset(asset,cache_dir)
        n,p=read_cell(path,asset)
        cells.append(evaluate_cell(asset,n,p))
    return {"dataset_id":"DANDI:"+cohort["dataset_id"],"version":cohort["version"],"doi":cohort["doi"],
            "license":cohort["license"],"citation":version["citation"],
            "experiment_role":"exploratory within-cell current-level split; no untouched donor or model promotion",
            "split_rule":"ordered distinct negative milli-pA levels, interior ranks 1,4,... held out; >0 reserved; no reassignment after quality rejection",
            "engineering_acceptance":{"min_relative_rmse_gain_each_heldout_level":MIN_LEVEL_IMPROVEMENT,
                                      "max_rmse_mV_each_heldout_level":MAX_LEVEL_RMSE_MV,
                                      "all_heldout_levels_present":True,"optimizer_bound_touched":False},
            "cells":cells}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache-dir",type=Path)
    p.add_argument("--output",type=Path,required=True)
    args=p.parse_args()
    if args.cache_dir:
        report=run(args.cache_dir)
    else:
        with tempfile.TemporaryDirectory(prefix="human-passive-") as d:
            report=run(Path(d))
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(report,indent=2,allow_nan=False)+"\n",encoding="utf-8")
    print(json.dumps({"dataset_id":report["dataset_id"],
                      "statuses":{x["asset_id"]:x["status"] for x in report["cells"]},
                      "heldout_metrics":[{"asset_id":x["asset_id"],
                                          "default":x["heldout_default"]["level_balanced_mean_rmse_mV"],
                                          "fit":x["heldout_fitted"]["level_balanced_mean_rmse_mV"]}
                                         for x in report["cells"] if "heldout_fitted" in x]},indent=2))


if __name__=="__main__":
    main()
