"""Synthetic-only causal prehistory adaptation-state estimator.

One fixed pre-onset window, no target response, threshold fit or real
source adapter. Diagnostic residual thresholds are engineering checks.
"""
from dataclasses import dataclass,field
import math
import numpy as np
from data.empirical.human_patchseq import additional_active as legacy
from data.empirical.human_patchseq import calibrate_passive as passive_legacy

NATIVE_DT_MS=.02
PRE_SAMPLES=4996
WINDOW_INTERVALS=999
N_WINDOWS=5
WINDOW_MS=WINDOW_INTERVALS*NATIVE_DT_MS
INITIAL_MEDIAN_SAMPLES=250
HOLD_TOL_PA=1.
RESIDUAL_TOL_PA=5.
LEAVE_ONE_SPREAD_TOL_PA=5.
MIN_INFORMATION_RATIO=.1

CURRENT_UNITS={"A":1e12,"Amps":1e12,"pA":1.}
VOLTAGE_UNITS={"V":1e3,"Volts":1e3,"mV":1.}

def require(ok,why):
    if not ok:raise ValueError(why)

@dataclass(frozen=True)
class SyntheticPrehistory:
    t_ms:np.ndarray=field(repr=False)
    voltage_mV:np.ndarray=field(repr=False)
    current_pA:np.ndarray=field(repr=False)
    holding_pA:float
    legacy_initial_v_mV:float
    origin:str="synthetic"
    role:str="train"

def prepare_prehistory(t,current,voltage,*,time_unit,current_unit,voltage_unit,
    current_conversion,voltage_conversion,current_offset_si,voltage_offset_si,
    holding_pA,legacy_initial_v_mV,origin,role):
    require(origin=="synthetic" and role=="train","real_or_nontraining_source_not_qualified")
    require(time_unit=="ms" and current_unit in CURRENT_UNITS and voltage_unit in VOLTAGE_UNITS,
            "unknown_physical_units")
    scales=(current_conversion,voltage_conversion)
    require(all(type(x) in (int,float) and math.isfinite(x) and x>0 for x in scales)
            and current_offset_si==0 and voltage_offset_si==0,"unverified_scale_or_offset")
    require(all(type(x) is np.ndarray and x.shape==(PRE_SAMPLES,) and
                x.dtype.kind in "iuf" for x in (t,current,voltage)),
            "incomplete_or_wrong_pre_history_shape")
    tm=np.asarray(t,dtype=np.float64)
    i=np.asarray(current,dtype=np.float64)*CURRENT_UNITS[current_unit]*current_conversion
    v=np.asarray(voltage,dtype=np.float64)*VOLTAGE_UNITS[voltage_unit]*voltage_conversion
    require(np.isfinite(tm).all() and np.isfinite(i).all() and np.isfinite(v).all(),
            "nonfinite_pre_history")
    expected=np.arange(-PRE_SAMPLES,0,dtype=np.float64)*NATIVE_DT_MS
    require(np.all(tm<0.) and np.allclose(tm,expected,rtol=0.,atol=1e-9),
            "pre_onset_axis_gap_or_future_sample")
    require(np.max(np.abs(i))<=10000. and np.max(np.abs(v))<=250.,
            "synthetic_signal_outside_bound")
    require(type(holding_pA) in (int,float) and math.isfinite(holding_pA)
            and np.max(np.abs(i-holding_pA))<=HOLD_TOL_PA,
            "nonquiet_measured_holding")
    require(np.max(v)<legacy.THRESHOLD_MV,"prehistory_suprathreshold")
    drift=abs(float(np.median(v[:PRE_SAMPLES//2]))-float(np.median(v[PRE_SAMPLES//2:])))
    require(drift<=passive_legacy.BASELINE_DRIFT_MAX_MV,"unstable_pre_history_voltage")
    expected_v=float(np.median(v[-INITIAL_MEDIAN_SAMPLES:]))
    require(type(legacy_initial_v_mV) in (int,float) and math.isfinite(legacy_initial_v_mV)
            and abs(expected_v-legacy_initial_v_mV)<=1e-9,
            "legacy_causal_initial_voltage_mismatch")
    # Own private synthetic copies. Never accept a post-onset sample.
    tm=tm.copy();i=i.copy();v=v.copy()
    for x in (tm,i,v):x.setflags(write=False)
    return SyntheticPrehistory(tm,v,i,float(holding_pA),float(legacy_initial_v_mV))

def stable_coefficients(dt,tau):
    require(math.isfinite(dt) and math.isfinite(tau) and dt>0. and tau>0.,"invalid_time_constant")
    q=dt/tau
    require(math.isfinite(q) and 0.<q<=1.,"unstable_step_ratio")
    om=-math.expm1(-q)
    if q<=1e-3:
        # Avoid subtracting two nearly equal O(q) terms. Terms through
        # q^6 are ample at this fixed native grid and original tau bounds.
        coeff=q*(.5+q*(-1./6.+q*(1./24.+q*(-1./120.+q*(1./720.+q*(-1./5040.))))))
        third=q*q*(1./6.+q*(-1./24.+q*(1./120.+q*(-1./720.+q*(1./5040.)))))
    else:
        coeff=1.-om/q
        third=q/2.-coeff
    return om,coeff,third

def linear_drive_step(w,drive0,drive1,dt,tau):
    """Exact exponential adaptation update and integral for linear drive."""
    om,coeff,third=stable_coefficients(dt,tau)
    delta=drive1-drive0
    nxt=w+om*(drive0-w)+delta*coeff
    integral=w*dt+(drive0-w)*dt*coeff+delta*tau*third
    require(math.isfinite(nxt) and math.isfinite(integral),"nonfinite_adaptation_recurrence")
    return nxt,integral

def estimate_causal_w0(pre,parameters,*,passive):
    require(isinstance(pre,SyntheticPrehistory) and pre.origin=="synthetic" and pre.role=="train",
            "real_or_nontraining_source_not_qualified")
    # Revalidate typed input too; a manually constructed object must not
    # bypass exact causal time/QC checks.
    pre=prepare_prehistory(pre.t_ms,pre.current_pA,pre.voltage_mV,time_unit="ms",
        current_unit="pA",voltage_unit="mV",current_conversion=1.,voltage_conversion=1.,
        current_offset_si=0.,voltage_offset_si=0.,holding_pA=pre.holding_pA,
        legacy_initial_v_mV=pre.legacy_initial_v_mV,origin=pre.origin,role=pre.role)
    p=np.asarray(parameters,dtype=np.float64)
    require(p.shape==legacy.DEFAULT.shape and np.isfinite(p).all()
            and np.all(p>=legacy.LOW) and np.all(p<=legacy.HIGH),"parameters_outside_original_bounds")
    require(len(passive)==3 and np.isfinite(passive).all() and
            passive[0]>0 and passive[1]>0,"invalid_frozen_passive")
    c,g,el=map(float,passive);vt,delta,_,a,tau,_=map(float,p)
    v=pre.voltage_mV;i=pre.current_pA
    # h is the known adaptation response to measured linear-between-samples
    # voltage with h(start)=0. A is the unknown-state exponential basis.
    drive=a*(v-el)
    membrane=-g*(v-el)+g*delta*np.exp(np.clip((v-vt)/delta,-50.,20.))
    h=0.;h_integrals=[];membrane_integrals=[]
    for j in range(PRE_SAMPLES-1):
        h,integ=linear_drive_step(h,float(drive[j]),float(drive[j+1]),NATIVE_DT_MS,tau)
        h_integrals.append(integ)
        membrane_integrals.append(NATIVE_DT_MS*(.5*float(membrane[j]+membrane[j+1])+float(i[j])))
    # Window charges from known currents and measured V, with actual
    # prehistory endpoint voltage only (no onset or post-onset samples).
    A=[];R=[]
    for j in range(N_WINDOWS):
        start=j*WINDOW_INTERVALS;stop=(j+1)*WINDOW_INTERVALS
        A.append(tau*math.exp(-start*NATIVE_DT_MS/tau)*(-math.expm1(-WINDOW_MS/tau)))
        R.append(math.fsum(membrane_integrals[start:stop])-
                 c*float(v[stop]-v[start])-math.fsum(h_integrals[start:stop]))
    x=np.asarray(A[:4]);y=np.asarray(R[:4]);den=float(np.dot(x,x))
    ratio=math.sqrt(den)/WINDOW_MS
    report={"status":"abstain_unidentifiable_prehistory","synthetic_only":True,
            "training_only":True,"post_onset_samples_used":0,"pre_samples":PRE_SAMPLES,
            "window_intervals":WINDOW_INTERVALS,"window_ms":WINDOW_MS,
            "information_ratio":ratio,"causal_w0_pA":None,"biological_pass":False}
    if not math.isfinite(den) or den<=1e-12 or ratio<MIN_INFORMATION_RATIO:return report
    ws=float(np.dot(x,y)/den)
    # The final interval (-.02,0) is propagated with the last PRE-onset
    # voltage held constant; no target response at t=0 is accessed.
    h0,_=linear_drive_step(h,float(drive[-1]),float(drive[-1]),NATIVE_DT_MS,tau)
    factor=math.exp(-PRE_SAMPLES*NATIVE_DT_MS/tau)
    w0=ws*factor+h0
    last_error=(R[4]-A[4]*ws)/WINDOW_MS
    residual=np.asarray(R[:4])-x*ws
    fit_rmse=float(np.sqrt(np.mean((residual/WINDOW_MS)**2)))
    leave=[]
    for j in range(4):
        xx=np.delete(x,j);yy=np.delete(y,j);dd=float(np.dot(xx,xx))
        if not math.isfinite(dd) or dd<=1e-12:return report
        leave.append(float(np.dot(xx,yy)/dd)*factor+h0)
    spread=max(leave)-min(leave)
    steady=float(legacy.holding_balance(pre.legacy_initial_v_mV,pre.holding_pA,vt,delta,g,el))
    report.update(held_last_window_abs_residual_pA=abs(last_error),
                  training_window_residual_rmse_pA=fit_rmse,
                  leave_one_window_w0_spread_pA=spread,
                  prior_instantaneous_holding_balance_pA=steady,
                  zero_adaptation_control_pA=0.,
                  prehistory_initial_state_sensitivity=factor)
    if not all(math.isfinite(x) for x in (ws,w0,last_error,fit_rmse,spread,steady)):return report
    if fit_rmse>RESIDUAL_TOL_PA or abs(last_error)>RESIDUAL_TOL_PA or spread>LEAVE_ONE_SPREAD_TOL_PA:
        report["status"]="abstain_prehistory_balance_or_identifiability"
        return report
    report.update(status="synthetic_causal_state_estimate_only",
                  causal_w0_pA=w0,estimated_start_w_pA=ws,
                  fixed_active_parameters=True,real_fit_qualified=False)
    return report
