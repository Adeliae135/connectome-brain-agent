"""Synthetic-only 19-s variable-current normalization and replay diagnostic.

No real-source adapter, data access, optimizer, or model qualification.
The future adapter must verify provider provenance and may not pass real
signals into this module. Existing long-square endpoint is unchanged.
"""
from dataclasses import dataclass, field
import hashlib
import math
import struct
import numpy as np
from data.empirical.human_patchseq import additional_active as legacy
from scripts.human_multiprotocol_anchor_diagnostic import proper_scores

NATIVE_MS=.02
COMMON_MS=.1
TICK_MS=.01
GRID_TICKS={.1:10,.05:5,.02:2}
MAX_NATIVE_SAMPLES=950_000
MAX_ENSEMBLE=128
UNITS={"V":1e3,"Volts":1e3,"mV":1.,"A":1e12,"Amps":1e12,"pA":1.}
CURRENT_UNITS={"A","Amps","pA"}
VOLTAGE_UNITS={"V","Volts","mV"}
NUMERICAL_EVENT_TOL_MS=.5
NUMERICAL_VOLTAGE_RMSE_MV=.5

def require(ok,reason):
    if not ok:raise ValueError(reason)

@dataclass(frozen=True)
class SyntheticTrial:
    command_pA:np.ndarray=field(repr=False)
    voltage_mV:np.ndarray=field(repr=False)
    origin_s:float
    horizon_ms:float
    initial_mV:float
    holding_pA:float
    group_digest:str
    role:str="diagnostic_train_only"
    origin:str="synthetic"

def normalize_synthetic_trial(current,voltage,*,current_unit,voltage_unit,
                              current_conversion,voltage_conversion,
                              current_offset_si,voltage_offset_si,
                              current_dt_ms,voltage_dt_ms,current_origin_s,
                              voltage_origin_s,holding_pA,initial_mV,origin,role):
    require(origin=="synthetic" and role=="diagnostic_train_only",
            "real_or_nontraining_source_not_qualified")
    require(current_unit in CURRENT_UNITS and voltage_unit in VOLTAGE_UNITS,
            "unknown_physical_units")
    require(current_dt_ms==NATIVE_MS and voltage_dt_ms==NATIVE_MS and
            math.isfinite(current_origin_s) and current_origin_s==voltage_origin_s,
            "unaligned_native_axes")
    scales=(current_conversion,voltage_conversion)
    require(all(type(x) in (int,float) and math.isfinite(x) and x>0 for x in scales)
            and current_offset_si==0 and voltage_offset_si==0,
            "unverified_scale_or_offset")
    require(type(current) is np.ndarray and type(voltage) is np.ndarray and
            current.dtype.kind in "iuf" and voltage.dtype.kind in "iuf" and
            current.ndim==voltage.ndim==1 and current.shape==voltage.shape and
            5<=len(current)<=MAX_NATIVE_SAMPLES and len(current)%5==0,
            "incomplete_native_axes")
    i=np.asarray(current,dtype=np.float64)*UNITS[current_unit]*current_conversion
    v=np.asarray(voltage,dtype=np.float64)*UNITS[voltage_unit]*voltage_conversion
    require(np.isfinite(i).all() and np.isfinite(v).all() and
            np.max(np.abs(i))<=10000. and np.max(np.abs(v))<=250.,
            "nonfinite_or_outside_synthetic_bounds")
    require(type(holding_pA) in (int,float) and math.isfinite(holding_pA)
            and abs(holding_pA)<=10000. and
            type(initial_mV) in (int,float) and math.isfinite(initial_mV) and
            -250.<=initial_mV<legacy.THRESHOLD_MV,
            "invalid_causal_initial_state")
    # The delivered waveform is ABSOLUTE physical current, not an increment
    # relative to holding. Holding is recorded only; never added a second time.
    i=np.ascontiguousarray(i,dtype="<f8");v=np.ascontiguousarray(v,dtype="<f8")
    h=hashlib.sha256(b"adelie-synthetic-noise-v1\0"+struct.pack("<dQd",NATIVE_MS,len(i),float(holding_pA))+i.tobytes()).hexdigest()
    i.setflags(write=False);v.setflags(write=False)
    return SyntheticTrial(i,v,float(current_origin_s),len(i)*NATIVE_MS,
                          float(initial_mV),float(holding_pA),h)

def rebin_absolute_current(trial,dt_ms):
    """Exact piecewise-constant overlap on a 10-us common integer lattice."""
    require(isinstance(trial,SyntheticTrial) and trial.origin=="synthetic",
            "real_source_not_qualified")
    require(dt_ms in GRID_TICKS,"unavailable_solver_grid")
    width=GRID_TICKS[dt_ms]
    ticks=np.repeat(trial.command_pA,2)
    require(len(ticks)%width==0,"incomplete_solver_horizon")
    grid=ticks.reshape(-1,width).mean(axis=1)
    q0=float(np.sum(trial.command_pA,dtype=np.float64))*NATIVE_MS
    q1=float(np.sum(grid,dtype=np.float64))*dt_ms
    scale=max(1.,float(np.sum(np.abs(trial.command_pA)))*NATIVE_MS)
    require(np.isfinite(grid).all() and abs(q0-q1)<=1e-10*scale,
            "charge_not_conserved")
    return grid

@dataclass(frozen=True)
class Replay:
    dt_ms:float
    events_ms:np.ndarray=field(repr=False)
    common_voltage_mV:np.ndarray=field(repr=False)

def replay(trial,parameters,*,passive,dt_ms):
    """One deterministic trajectory, same legacy Euler/reset, no noise fit."""
    p=np.asarray(parameters,dtype=np.float64)
    require(p.shape==legacy.DEFAULT.shape and np.isfinite(p).all()
            and np.all(p>=legacy.LOW) and np.all(p<=legacy.HIGH),
            "parameter_outside_original_bounds")
    require(len(passive)==3 and np.isfinite(passive).all() and
            passive[0]>0 and passive[1]>0,"invalid_frozen_passive")
    cur=rebin_absolute_current(trial,dt_ms)
    c,g,el=map(float,passive)
    vt,delta,reset,a,tauw,b=map(float,p)
    v=trial.initial_mV;w=0.;events=[]
    ticks=GRID_TICKS[dt_ms]
    stride=10//ticks
    # Samples are at beginning of each native bin; all scoring grids are
    # [0,H) on EXACT common 0.1-ms samples, no interpolation of response.
    common=np.empty(len(trial.command_pA)//5,dtype=np.float64)
    common[0]=v
    for k,i in enumerate(cur,1):
        exp=g*delta*math.exp(max(-50.,min(20.,(v-vt)/delta)))
        nxt=v+dt_ms*(-g*(v-el)+exp-w+float(i))/c
        wp=w+dt_ms*(a*(v-el)-w)/tauw
        require(math.isfinite(nxt) and math.isfinite(wp),"nonfinite_solver_state")
        if nxt>=legacy.THRESHOLD_MV:
            if k<len(cur):events.append(k*ticks*TICK_MS)
            v=reset;w=wp+b
        else:v=nxt;w=wp
        if k%stride==0 and k<len(cur):common[k//stride]=v
    return Replay(dt_ms,np.asarray(events,dtype=np.float64),common)

def actual_native_events(trial):
    require(trial.origin=="synthetic","real_source_not_qualified")
    require(trial.voltage_mV[0]<legacy.THRESHOLD_MV,"ambiguous_onset")
    times,amb=legacy.detect_spikes(trial.voltage_mV,1000./NATIVE_MS)
    require(not amb,"ambiguous_native_spike_crossing")
    return times

def observed_mask(trial,actual):
    t=np.arange(len(trial.voltage_mV)//5,dtype=np.float64)*COMMON_MS
    v=trial.voltage_mV[::5]
    mask=v<legacy.THRESHOLD_MV
    # Observed-only mask fixed before any prediction; no candidate-dependent
    # spike windows that could hide voltage error. Use searchsorted slices.
    for x in actual:
        lo=np.searchsorted(t,x-legacy.SPIKE_MASK_MS,side="left")
        hi=np.searchsorted(t,x+legacy.SPIKE_MASK_MS,side="right")
        mask[lo:hi]=False
    require(np.mean(mask)>=.5,"insufficient_observed_voltage_coverage")
    return v,mask

def check_replay(trial,run):
    require(isinstance(run,Replay) and run.dt_ms in GRID_TICKS and
            run.common_voltage_mV.shape==(len(trial.voltage_mV)//5,) and
            np.isfinite(run.common_voltage_mV).all() and
            run.events_ms.ndim==1 and np.isfinite(run.events_ms).all() and
            np.all(run.events_ms>0) and np.all(run.events_ms<trial.horizon_ms)
            and np.all(np.diff(run.events_ms)>0),"invalid_replay")

def score_training_trial(trial,run):
    check_replay(trial,run)
    actual=actual_native_events(trial)
    pred=run.events_ms
    v,mask=observed_mask(trial,actual)
    rmse=float(np.sqrt(np.mean((run.common_voltage_mV[mask]-v[mask])**2)))
    first=float(abs(actual[0]-pred[0])) if len(actual) and len(pred) else None
    count_abs=abs(len(actual)-len(pred))
    # Frozen bounded-scale loss; no model optimizer in this packet.
    count=count_abs/max(3,len(actual))
    f1=legacy.event_f1(actual,pred)
    first_term=min(first/10.,10.) if first is not None else (0. if not len(actual) and not len(pred) else 10.)
    score=count+(1.-f1)+first_term+(rmse/5.)
    per_trial=(count_abs<=max(2,.2*len(actual)) and f1>=.5 and
               (first is not None and first<=10. or not len(actual) and not len(pred))
               and rmse<=5.)
    return {"score":float(score),"actual_count":len(actual),"predicted_count":len(pred),
            "count_absolute_error":count_abs,"event_f1_5ms":float(f1),
            "first_error_conditional_ms":first,"subthreshold_rmse_mV":rmse,
            "voltage_coverage":float(np.mean(mask)),
            "training_numeric_checks":bool(per_trial),"not_holdout_or_biological_gate":True}

def convergence(trial,runs):
    require(set(runs)==set(GRID_TICKS),"missing_solver_grid")
    for dt,run in runs.items():
        check_replay(trial,run);require(run.dt_ms==dt,"solver_grid_mismatch")
    finest=runs[.02];checks={}
    # Numerical comparison uses same observed-only mask at all grids; it is
    # NOT the physical fitting gate. Compare complete ordered events.
    _,mask=observed_mask(trial,actual_native_events(trial))
    for dt in (.1,.05):
        x=runs[dt]
        same_count=len(x.events_ms)==len(finest.events_ms)
        maxerr=(float(np.max(np.abs(x.events_ms-finest.events_ms)))
                if same_count and len(x.events_ms) else 0. if same_count else None)
        rmse=float(np.sqrt(np.mean((x.common_voltage_mV[mask]-finest.common_voltage_mV[mask])**2)))
        ok=same_count and maxerr<=NUMERICAL_EVENT_TOL_MS and rmse<=NUMERICAL_VOLTAGE_RMSE_MV
        checks[str(dt)]={"same_count":same_count,"max_ordered_event_difference_ms":maxerr,
                         "common_voltage_rmse_mV":rmse,"numerically_eligible":bool(ok)}
    return {"checks":checks,"numerically_eligible":all(x["numerically_eligible"] for x in checks.values()),
            "biological_pass":False}

def group_training_objective(scored_groups):
    """Equal weight per full-command group, never weight by event count."""
    require(type(scored_groups) is dict and bool(scored_groups),"missing_training_group")
    require(all(type(x) in (list,tuple) and len(x)==4 for x in scored_groups.values()),
            "need_four_complete_repeats_per_group")
    # All-silent or no genuine active predicted support cannot establish fit.
    active=[z for rows in scored_groups.values() for z in rows if z["actual_count"]>0]
    checks=all(z["training_numeric_checks"] for rows in scored_groups.values() for z in rows)
    return {"group_balanced_score":float(np.mean([np.mean([z["score"] for z in rows])
                                                    for rows in scored_groups.values()])),
            "all_training_checks":bool(checks and active and all(z["predicted_count"]>0 for z in active)),
            "active_observations":len(active),"promotion":False}

def synthetic_ensemble_scores(trial,predictions):
    """Reuse #558 variable-horizon proper scoring ONLY on synthetic trials."""
    require(trial.origin=="synthetic" and 1<=len(predictions)<=MAX_ENSEMBLE,
            "real_or_invalid_ensemble")
    actual=actual_native_events(trial)
    for p in predictions:check_replay(trial,p)
    require(len({p.dt_ms for p in predictions})==1,"mixed_ensemble_solver_grids")
    # The normalized IBS is invariant under a linear changes of time axis:
    # (1/H) integral_0^H B(t) dt = integral_0^1 B(H*u) du.
    # Reuse #558's pure synthetic score at a normalized axis of length 1.
    # This is not an observation truncation, latency change or actual fit.
    # Its physical-horizon qualification is untouched; a future real
    # implementation needs an independent review of normalized scoring.
    H=trial.horizon_ms
    return proper_scores([float(p.events_ms[0])/H if len(p.events_ms) else None for p in predictions],
                         [len(p.events_ms) for p in predictions],
                         float(actual[0])/H if len(actual) else None,len(actual),
                         horizon_ms=1.,observed_complete=True,ensemble_complete=True)
