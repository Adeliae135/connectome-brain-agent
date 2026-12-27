"""Prospective synthetic-only event-localized RK4 numerical remedy.

Fixed .01ms candidate vs .005ms reference, native .02ms piecewise-constant
current. No actual source reader, optimizer, runtime/default change or fit.
"""
import math
import numpy as np
from data.empirical.human_patchseq import additional_active as legacy
from scripts.human_noise_variable_current_diagnostic import (
    SyntheticTrial, require, NUMERICAL_EVENT_TOL_MS,
    NUMERICAL_VOLTAGE_RMSE_MV,
)
from dataclasses import dataclass,field

CANDIDATE_DT_MS=.01
REFERENCE_DT_MS=.005
BISECTION_STEPS=20
MAX_EVENTS_PER_SUBSTEP=2

@dataclass(frozen=True)
class LocalizedReplay:
    dt_ms:float
    events_ms:np.ndarray=field(repr=False)
    common_voltage_mV:np.ndarray=field(repr=False)

def localized_replay(trial,parameters,*,passive,dt_ms):
    require(isinstance(trial,SyntheticTrial) and trial.origin=="synthetic" and
            trial.role=="diagnostic_train_only","real_source_not_qualified")
    require(dt_ms in (CANDIDATE_DT_MS,REFERENCE_DT_MS),"unregistered_substep")
    params=np.asarray(parameters,dtype=np.float64)
    require(params.shape==legacy.DEFAULT.shape and np.isfinite(params).all() and
            np.all(params>=legacy.LOW) and np.all(params<=legacy.HIGH),
            "parameter_outside_original_bounds")
    require(len(passive)==3 and np.isfinite(passive).all() and passive[0]>0
            and passive[1]>0,"invalid_frozen_passive")
    nsub=round(.02/dt_ms)
    require(nsub in (2,4) and nsub*dt_ms==.02,"unaligned_native_interval")
    c,g,el=map(float,passive)
    vt,delta,reset,a,tauw,b=map(float,params)
    cutoff=legacy.THRESHOLD_MV
    inv_c=1./c;inv_tauw=1./tauw;exp_scale=g*delta
    def rhs(v,w,I):
        # Stage extrapolation beyond event cutoff is used only to bracket
        # crossing; evaluate at cutoff, not a physical post-spike trajectory.
        vv=min(v,cutoff)
        exponent=max(-50.,min(20.,(vv-vt)/delta))
        return ((-g*(vv-el)+exp_scale*math.exp(exponent)-w+I)*inv_c,
                (a*(vv-el)-w)*inv_tauw)
    def step(v,w,h,I):
        k1,l1=rhs(v,w,I)
        v2=v+.5*h*k1;w2=w+.5*h*l1;k2,l2=rhs(v2,w2,I)
        v3=v+.5*h*k2;w3=w+.5*h*l2;k3,l3=rhs(v3,w3,I)
        v4=v+h*k3;w4=w+h*l3;k4,l4=rhs(v4,w4,I)
        end_v=v+h*(k1+2.*k2+2.*k3+k4)/6.
        end_w=w+h*(l1+2.*l2+2.*l3+l4)/6.
        return end_v,end_w,max(v,v2,v3,v4)
    v=trial.initial_mV;w=0.
    common=np.empty(len(trial.command_pA)//5,dtype=np.float64);common[0]=v
    events=[];n=len(trial.command_pA)
    for k,current in enumerate(trial.command_pA):
        I=float(current)
        for sub in range(nsub):
            rem=dt_ms;elapsed=0.;crossings=0
            while rem>0.:
                end_v,end_w,stage=step(v,w,rem,I)
                require(math.isfinite(end_v) and math.isfinite(end_w) and math.isfinite(stage),
                        "nonfinite_localized_state")
                if end_v<cutoff:
                    require(stage<cutoff,"unbracketed_internal_stage_crossing")
                    v=end_v;w=end_w;break
                require(crossings<MAX_EVENTS_PER_SUBSTEP,"multiple_event_bracket_ambiguity")
                lo=0.;hi=rem
                # Fixed bisection count. A prefix ending below cutoff that
                # contains an extrapolated internal crossing is ambiguous.
                for _ in range(BISECTION_STEPS):
                    mid=.5*(lo+hi)
                    vm,wm,sm=step(v,w,mid,I)
                    require(math.isfinite(vm) and math.isfinite(wm) and math.isfinite(sm),
                            "nonfinite_event_prefix")
                    if vm>=cutoff:hi=mid
                    else:
                        require(sm<cutoff,"unbracketed_event_prefix")
                        lo=mid
                require(hi>0. and hi<=rem,"invalid_event_bracket")
                vm,wm,sm=step(v,w,hi,I)
                require(math.isfinite(wm) and vm>=cutoff,"event_bracket_not_reproduced")
                elapsed+=hi
                event_time=k*.02+sub*dt_ms+elapsed
                require(not events or event_time>events[-1],"nonincreasing_event_times")
                if event_time<trial.horizon_ms-1e-10:events.append(event_time)
                v=reset;w=wm+b
                require(math.isfinite(w) and v<cutoff,"invalid_event_reset")
                crossings+=1
                rem-=hi
                require(rem>=0.,"negative_remaining_substep")
        if (k+1)%5==0 and k+1<n:common[(k+1)//5]=v
    require(np.isfinite(common).all(),"nonfinite_common_voltage")
    return LocalizedReplay(dt_ms,np.asarray(events,dtype=np.float64),common)

def compare_substeps(candidate,reference):
    require(candidate.dt_ms==CANDIDATE_DT_MS and reference.dt_ms==REFERENCE_DT_MS,
            "wrong_predeclared_candidate_or_reference")
    require(candidate.common_voltage_mV.shape==reference.common_voltage_mV.shape and
            candidate.common_voltage_mV.ndim==1 and
            len(candidate.common_voltage_mV)>0 and
            np.isfinite(candidate.common_voltage_mV).all() and
            np.isfinite(reference.common_voltage_mV).all(),
            "invalid_common_voltage_axis")
    for x in (candidate,reference):
        require(x.events_ms.ndim==1 and np.isfinite(x.events_ms).all() and
                np.all(np.diff(x.events_ms)>0),"invalid_ordered_events")
    n=len(candidate.events_ms);m=len(reference.events_ms)
    same=n==m
    displacement=float(np.max(np.abs(candidate.events_ms-reference.events_ms))) if same and n else 0. if same else None
    rmse=float(np.sqrt(np.mean((candidate.common_voltage_mV-reference.common_voltage_mV)**2)))
    # Full common sample axis (no observed/candidate-dependent mask).
    ok=same and n>0 and displacement<=NUMERICAL_EVENT_TOL_MS and rmse<=NUMERICAL_VOLTAGE_RMSE_MV
    return {"candidate_events":n,"reference_events":m,"equal_count":same,
            "max_ordered_event_displacement_ms":displacement,
            "full_common_voltage_rmse_mV":rmse,"numerically_eligible":bool(ok),
            "biological_pass":False}
