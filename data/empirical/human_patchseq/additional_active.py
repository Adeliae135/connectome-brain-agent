"""Training-only active AdEx search on the one exploratory passive pass.

The 000337 cohort and positive levels were already inspected for waveform
availability. Freeze C/gL/EL from #333; this is neither a donor-independent
test nor a parameter promotion. The independent check is within-cell,
with 50/125/200 pA held out and no reallocation after response QC.
"""
from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import dataclass
import json
import math
from pathlib import Path
import tempfile

import numpy as np

from .acquire import (HUMAN_SPECIES, _file_digest, _require, acquire_asset,
                      paired_arrays, square_main_pulse)
from .additional_release import COHORT, RESPONSE, STIMULUS, clamp_inventory, resolve_release
from .additional_passive import EXPECTED, INVENTORY_KEYS
from .calibrate_passive import BASELINE_DRIFT_MAX_MV, current_key

ASSET = "1412229e-ca1c-43b7-8a89-89c503698fab"
PASSIVE = (33.86237450440851, 2.2164032080180784, -69.76298064607714)
TRAIN = (25000, 75000, 100000, 150000, 175000, 225000)
HOLD = (50000, 125000, 200000)
OUT_OF_RANGE = (3000000,)
DT_MS = .1
DURATION_MS = 1000.
N_STEPS = int(DURATION_MS/DT_MS)
THRESHOLD_MV = -20.
SPIKE_PEAK_MV = -10.
MIN_UPSTROKE_MV_PER_MS = 10.
MIN_INTERVAL_MS = 1.
SPIKE_MASK_MS = 2.
# Same active defaults as core.AdExParameters, cutoff -20 as existing
# empirical replay for event comparison. Freeze before reading response.
NAMES = ("exponential_threshold_mV", "slope_factor_mV", "reset_potential_mV",
         "adaptation_coupling_nS", "adaptation_time_constant_ms", "spike_adaptation_pA")
DEFAULT = np.array([-50., 2., -65., 2., 100., 20.])
LOW = np.array([-62., .5, -80., 0., 20., 0.])
HIGH = np.array([-35., 4., -45., 5., 400., 120.])
SEED = 20261223
SEARCH_COUNT = 256
REFINE_COUNT = 128


@dataclass
class ActiveObservation:
    sweep_number: int
    level_key: int
    holding_pA: float
    initial_mV: float
    sample_times_ms: np.ndarray
    response_mV: np.ndarray
    spikes_ms: np.ndarray


def detect_spikes(voltage, rate):
    """Threshold/upstroke/peak-qualified native events, no voltage resampling.

    Distinguish ambiguous candidate crossings rather than silently counting
    slow depolarization or duplicate threshold chatter as action potentials.
    """
    v=np.asarray(voltage,dtype=np.float64)
    _require(v.ndim==1 and v.size>1 and np.isfinite(v).all() and rate>0,
             "invalid native trace")
    crossings=np.flatnonzero((v[:-1]<THRESHOLD_MV)&(v[1:]>=THRESHOLD_MV))+1
    peaks=max(1,math.ceil(.001*rate))
    accepted=[]
    ambiguous=0
    for index in crossings:
        ms=index*1000/rate
        if accepted and ms-accepted[-1]<MIN_INTERVAL_MS:
            continue
        slope=(v[index]-v[index-1])*rate/1000
        if slope<MIN_UPSTROKE_MV_PER_MS or np.max(v[index:min(index+peaks+1,len(v))])<SPIKE_PEAK_MV:
            ambiguous+=1
        else:
            accepted.append(ms)
    return np.asarray(accepted,dtype=np.float64),ambiguous


def read_observation(v,i,rate,pulse,number,*,allowed_levels=(*TRAIN,*HOLD)):
    a,b=pulse["start_sample"],pulse["end_sample_exclusive"]
    quiet=math.ceil(.1*rate)
    _require(a>=quiet and b+quiet<=len(v),"missing pre/post windows")
    key=current_key(pulse["step_pA"])
    _require(key in allowed_levels,"unassigned active level")
    _require(abs((b-a)*1000/rate-DURATION_MS)<1e-6,"unexpected main-step duration")
    pre=v[a-quiet:a]
    drift=abs(float(np.median(pre[:quiet//2]))-float(np.median(pre[quiet//2:])))
    if drift>BASELINE_DRIFT_MAX_MV:
        return None,"unstable_voltage_baseline"
    if np.max(pre)>=THRESHOLD_MV:
        return None,"baseline_suprathreshold"
    holding=float(np.median(i[a-quiet:a]))
    initial=float(np.median(pre[-max(1,math.ceil(.005*rate)):]))
    response=v[a:b].copy()
    spikes,ambiguous=detect_spikes(response,rate)
    if ambiguous:
        return None,"ambiguous_spike_crossing"
    return ActiveObservation(number,key,holding,initial,
                             np.arange(len(response))*1000/rate,response,spikes),"accepted"


def load_observations(path,asset):
    from pynwb import NWBHDF5IO
    _require(path.stat().st_size==asset["bytes"] and _file_digest(path)==asset["sha256"],
             "source checksum mismatch")
    accepted, rejected, excluded = [], [], []
    counts, source_rejected = Counter(), Counter()
    paired_samples=0
    candidates=0
    with NWBHDF5IO(str(path),"r",load_namespaces=True) as io:
        n=io.read()
        _require(n.subject is not None and n.subject.species in HUMAN_SPECIES,"expected human source")
        responses,_=clamp_inventory(list(n.acquisition.values()),RESPONSE)
        stimuli,_=clamp_inventory(list(n.stimulus.values()),STIMULUS)
        _require(responses and responses.keys()==stimuli.keys(),"unpaired source inventory")
        for number in sorted(responses):
            try:
                v,i,rate,kind=paired_arrays(responses[number],stimuli[number])
            except (ValueError,TypeError,AttributeError) as e:
                source_rejected[type(e).__name__+": "+str(e)]+=1
                continue
            paired_samples+=len(v)
            counts[kind]+=1
            if kind!="CurrentClampSeries":
                continue
            v,i=v*1e3,i*1e12
            _require(np.isfinite(v).all() and np.isfinite(i).all(),"nonfinite SI conversion")
            pulse=square_main_pulse(i,rate)
            if pulse["status"]!="candidate":
                continue
            candidates+=1
            key=current_key(pulse["step_pA"])
            if key<=0:
                continue
            if key in OUT_OF_RANGE:
                excluded.append({"sweep_number":number,"step_pA":key/1000,"reason":"predeclared_current_range"})
                continue
            _require(key in TRAIN or key in HOLD,"unplanned positive level")
            o,status=read_observation(v,i,rate,pulse,number)
            if o is None:
                rejected.append({"sweep_number":number,"step_pA":key/1000,"reason":status})
            else:
                accepted.append(o)
    inventory=(len(responses),counts["CurrentClampSeries"],counts["VoltageClampSeries"],
               sum(source_rejected.values()),paired_samples,candidates)
    _require(inventory==EXPECTED[ASSET],"source inventory differs from prior #329")
    observed=[o.level_key for o in accepted]+[current_key(r["step_pA"]) for r in rejected]
    _require(sorted(observed)==sorted((*TRAIN,*HOLD)) and
             [current_key(r["step_pA"]) for r in excluded]==list(OUT_OF_RANGE),
             "locked sweep levels differ")
    return accepted,rejected,excluded


def holding_balance(voltage,holding,vt,delta,g,el):
    """Experimental initial current balance under the measured pre-step holding."""
    return -g*(voltage-el)+g*delta*np.exp(np.clip((voltage-vt)/delta,-50.,20.))+holding


def simulate(parameters,rows,*,lif=False,record=False,passive=PASSIVE,steady_holding=False):
    """Batched float64 reference matching core's single-step Euler equation.

    Main square pulse plus measured holding current. Initial adaptation zero
    as in core replay. Model event cutoff -20 mV, reset after event. No
    extra refractory mechanism added to AdEx runtime contract.
    """
    p=np.asarray(parameters,dtype=np.float64)
    _require(p.ndim==2 and p.shape[1]==len(NAMES) and np.isfinite(p).all() and rows,
             "invalid model batch")
    vt,delta,reset,a,tauw,b=(p[:,k,None] for k in range(len(NAMES)))
    _require((delta>0).all() and (tauw>0).all() and (a>=0).all() and (b>=0).all(),
             "invalid active parameters")
    c,g,el=passive
    _require(np.isfinite(passive).all() and c>0 and g>0,"invalid passive parameters")
    cur=np.array([o.holding_pA+o.level_key/1000 for o in rows])[None,:]
    voltage=np.broadcast_to(np.array([o.initial_mV for o in rows]),(len(p),len(rows))).copy()
    _require(not (lif and steady_holding),"holding initialization is AdEx-only")
    holding=np.array([o.holding_pA for o in rows])[None,:]
    w=holding_balance(voltage,holding,vt,delta,g,el) if steady_holding else np.zeros_like(voltage)
    _require(np.isfinite(w).all(),"nonfinite initial adaptation")
    counts=np.zeros(voltage.shape,dtype=np.int32)
    first=np.full(voltage.shape,np.nan)
    bins=np.zeros((10,*voltage.shape),dtype=np.int32)
    trace=np.empty((N_STEPS+1,*voltage.shape)) if record else None
    events=np.zeros((N_STEPS,*voltage.shape),dtype=bool) if record else None
    if record:trace[0]=voltage
    for k in range(N_STEPS):
        if lif:
            dv=(-g*(voltage-el)+cur)/c
            next_v=voltage+DT_MS*dv
            cross=next_v>=-50.
            voltage=np.where(cross,-65.,next_v)
        else:
            exp=g*delta*np.exp(np.clip((voltage-vt)/delta,-50.,20.))
            next_v=voltage+DT_MS*(-g*(voltage-el)+exp-w+cur)/c
            w=w+DT_MS*(a*(voltage-el)-w)/tauw
            cross=next_v>=THRESHOLD_MV
            voltage=np.where(cross,reset,next_v)
            w=np.where(cross,w+b,w)
        counts+=cross
        first=np.where(cross&np.isnan(first),(k+1)*DT_MS,first)
        bins[min(9,k//1000)]+=cross
        if record:
            trace[k+1]=voltage
            events[k]=cross
    _require(np.isfinite(voltage).all() and np.isfinite(w).all(),"nonfinite numerical state")
    return counts,first,bins,trace,events


def level_balanced_mean(values,levels):
    """Equal weight to each current level, including repeated sweeps."""
    values=np.asarray(values,dtype=float)
    levels=np.asarray(levels)
    _require(levels.ndim==1 and len(levels)>0 and values.shape[-1]==len(levels),
             "invalid grouped values")
    return np.stack([values[...,levels==k].mean(axis=-1) for k in np.unique(levels)],axis=-1).mean(axis=-1)


def training_loss(parameters,rows,*,lif=False,train_levels=TRAIN,passive=PASSIVE):
    _require(rows and all(o.level_key in train_levels for o in rows),"heldout response in optimizer")
    counts,first,bins,_,_=simulate(parameters,rows,lif=lif,passive=passive)
    true_counts=np.array([len(o.spikes_ms) for o in rows])
    true_first=np.array([o.spikes_ms[0] if len(o.spikes_ms) else np.nan for o in rows])
    true_bins=np.stack([np.histogram(o.spikes_ms,bins=np.linspace(0,1000,11))[0] for o in rows],axis=1)
    denom=np.maximum(true_counts,3)
    count_error=np.abs(counts-true_counts)/denom
    bin_error=np.abs(bins-true_bins[:,None,:]).sum(axis=0)/denom
    both=np.isfinite(first)&np.isfinite(true_first)
    first_error=np.where(both,np.minimum(np.abs(first-true_first)/50.,2.),
                         np.where(np.isfinite(first)==np.isfinite(true_first),0.,2.))
    per_level=count_error+.5*bin_error+.5*first_error
    return level_balanced_mean(per_level,[o.level_key for o in rows])


def fit_train(rows,*,train_levels=TRAIN,passive=PASSIVE):
    _require(tuple(sorted({o.level_key for o in rows}))==tuple(train_levels),
             "missing training level; no reassignment")
    rng=np.random.default_rng(SEED)
    candidates=np.vstack([DEFAULT,rng.uniform(LOW,HIGH,(SEARCH_COUNT,len(NAMES)))])
    loss=training_loss(candidates,rows,train_levels=train_levels,passive=passive)
    best=candidates[int(np.argmin(loss))]
    # One predefined bounded refinement around the training-only winner.
    noise=rng.uniform(-.15,.15,(REFINE_COUNT,len(NAMES)))*(HIGH-LOW)
    local=np.clip(best+noise,LOW+1e-8,HIGH-1e-8)
    more=np.vstack([best,local])
    scores=training_loss(more,rows,train_levels=train_levels,passive=passive)
    chosen=more[int(np.argmin(scores))]
    return chosen,float(np.min(scores)),float(loss[0])


def event_f1(real,pred,window_ms=5.):
    # Chronological one-to-one matching with explicit misses and false positives.
    i=j=tp=0
    while i<len(real) and j<len(pred):
        if abs(real[i]-pred[j])<=window_ms:
            tp+=1;i+=1;j+=1
        elif real[i]<pred[j]:
            i+=1
        else:
            j+=1
    return 2*tp/(len(real)+len(pred)) if len(real)+len(pred) else 1.


def compare(parameters,rows,*,lif=False,passive=PASSIVE,steady_holding=False):
    _,_,_,trace,events=simulate(np.asarray(parameters)[None,:],rows,lif=lif,record=True,passive=passive,steady_holding=steady_holding)
    results=[]
    for j,o in enumerate(rows):
        actual=o.spikes_ms
        predicted=(np.flatnonzero(events[:,0,j])+1)*DT_MS
        first_error=float(abs(actual[0]-predicted[0])) if len(actual) and len(predicted) else None
        mask=np.ones(len(o.sample_times_ms),dtype=bool)
        for t in np.concatenate([actual,predicted]):
            mask&=np.abs(o.sample_times_ms-t)>SPIKE_MASK_MS
        reconstructed=np.interp(o.sample_times_ms,np.arange(N_STEPS+1)*DT_MS,trace[:,0,j])
        rmse=float(np.sqrt(np.mean((reconstructed[mask]-o.response_mV[mask])**2))) if mask.any() else None
        results.append({"step_pA":o.level_key/1000,"sweep_number":o.sweep_number,
                        "actual_spike_count":len(actual),"predicted_spike_count":len(predicted),
                        "count_absolute_error":abs(len(actual)-len(predicted)),
                        "first_spike_abs_error_ms":first_error,"event_f1_5ms":event_f1(actual,predicted),
                        "subthreshold_rmse_mV":rmse,"subthreshold_coverage":float(mask.mean())})
    return results


def evaluate(rows,rejected,excluded):
    train=sorted([r for r in rows if r.level_key in TRAIN],key=lambda r:r.level_key)
    held=sorted([r for r in rows if r.level_key in HOLD],key=lambda r:r.level_key)
    report={"train_levels_pA":[k/1000 for k in TRAIN],"heldout_levels_pA":[k/1000 for k in HOLD],
            "accepted_train_levels_pA":[o.level_key/1000 for o in train],
            "accepted_heldout_levels_pA":[o.level_key/1000 for o in held],
            "missing_train_levels_pA":[k/1000 for k in TRAIN if k not in {o.level_key for o in train}],
            "missing_heldout_levels_pA":[k/1000 for k in HOLD if k not in {o.level_key for o in held}],
            "accepted_sweeps":[{"step_pA":o.level_key/1000,"sweep_number":o.sweep_number,
                                 "observed_qualified_spikes":len(o.spikes_ms)} for o in (*train,*held)],
            "excluded_out_of_range":excluded,"quality_rejected":rejected}
    if tuple(o.level_key for o in train)!=TRAIN or tuple(o.level_key for o in held)!=HOLD:
        return {**report,"status":"insufficient_quality_after_locked_split"}
    fitted,loss,default_loss=fit_train(train)
    comparisons={"fitted":compare(fitted,held),"default_adex":compare(DEFAULT,held),
                 "frozen_passive_lif":compare(DEFAULT,held,lif=True)}
    criteria=[]
    for f,d,l in zip(comparisons["fitted"],comparisons["default_adex"],comparisons["frozen_passive_lif"]):
        count_ok=f["count_absolute_error"]<=max(2,.2*f["actual_spike_count"])
        latency_ok=(f["first_spike_abs_error_ms"] is not None and f["first_spike_abs_error_ms"]<=10.)
        event_ok=f["event_f1_5ms"]>=.5
        voltage_ok=f["subthreshold_coverage"]>=.5 and f["subthreshold_rmse_mV"] is not None and f["subthreshold_rmse_mV"]<=5.
        criteria.append({"step_pA":f["step_pA"],"count_ok":count_ok,"latency_ok":latency_ok,
                         "event_ok":event_ok,"voltage_ok":voltage_ok,
                         "pass":count_ok and latency_ok and event_ok and voltage_ok})
    means={k:{"mean_count_error":float(np.mean([x["count_absolute_error"] for x in v])),
              "mean_event_f1":float(np.mean([x["event_f1_5ms"] for x in v])),
              "mean_subthreshold_rmse_mV":float(np.mean([x["subthreshold_rmse_mV"] for x in v]))
                   if all(x["subthreshold_rmse_mV"] is not None for x in v) else None}
           for k,v in comparisons.items()}
    improves=all(means["fitted"]["mean_count_error"]<=.9*means[k]["mean_count_error"] and
                 means[k]["mean_count_error"]>0 for k in ("default_adex","frozen_passive_lif"))
    bound=bool(np.any((fitted-LOW)<1e-6)|np.any((HIGH-fitted)<1e-6))
    passed=all(c["pass"] for c in criteria) and improves and not bound
    return {**report,"status":"exploratory_active_pass" if passed else "exploratory_active_fail",
            "parameters":dict(zip(NAMES,map(float,fitted))),
            "training_loss":loss,"default_training_loss":default_loss,"bound_touched":bound,
            "heldout_comparisons":comparisons,"heldout_means":means,"criteria":criteria,
            "count_error_improves_vs_both_baselines":improves}


def run(cache_dir):
    cohort=json.loads(COHORT.read_text(encoding="utf-8"))
    version=resolve_release(cohort)
    asset=next(a for a in cohort["assets"] if a["asset_id"]==ASSET)
    cache_dir.mkdir(parents=True,exist_ok=True)
    rows,rejected,excluded=load_observations(acquire_asset(asset,cache_dir),asset)
    return {"dataset_id":"DANDI:000337","version":cohort["version"],"doi":cohort["doi"],
            "license":cohort["license"],"citation":version["citation"],"asset_id":ASSET,
            "frozen_passive":{"capacitance_pF":PASSIVE[0],"leak_conductance_nS":PASSIVE[1],"resting_potential_mV":PASSIVE[2]},
            "active_fit_policy":{"seed":SEED,"search_count":SEARCH_COUNT,"refine_count":REFINE_COUNT,
                                 "max_step_pA":250,"dt_ms":DT_MS,"cutoff_mV":THRESHOLD_MV},
            **evaluate(rows,rejected,excluded),
            "limitations":["Previously inspected single cell; not donor-independent.",
                           "Point neuron approximates event/reset, not action potential waveform.",
                           "Native spike detector is threshold/upstroke/peak-qualified engineering detector.",
                           "No runtime defaults or model parameters promoted."]}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache-dir",type=Path)
    p.add_argument("--output",type=Path,required=True)
    a=p.parse_args()
    if a.cache_dir:
        report=run(a.cache_dir)
    else:
        with tempfile.TemporaryDirectory(prefix="human-active-") as d:
            report=run(Path(d))
    a.output.parent.mkdir(parents=True,exist_ok=True)
    a.output.write_text(json.dumps(report,indent=2,allow_nan=False)+"\n",encoding="utf-8")
    print(json.dumps({k:report.get(k) for k in ("status","parameters","training_loss",
                                               "default_training_loss","quality_rejected",
                                               "heldout_means","criteria")},indent=2))


if __name__=="__main__":
    main()
