"""Synthetic-only independent adaptive DOP853 event reference.

One fixed 19-s independent synthetic fixture, error-controlled native-bin
integration; numerical agreement only, not rigorous crossing certification.
No real source adapter, fitting, runtime change or biological qualification.
"""
from dataclasses import dataclass, field
import math
import time
import numpy as np
from scipy.integrate import solve_ivp
from data.empirical.human_patchseq import additional_active as legacy
from scripts.human_noise_variable_current_diagnostic import (
    SyntheticTrial, require, NUMERICAL_EVENT_TOL_MS, NUMERICAL_VOLTAGE_RMSE_MV,
)

NATIVE_MS=.02
HORIZON_MS=19000.
NATIVE_SAMPLES=950_000
MAX_CPU_SECONDS=1800.
MAX_RHS_CALLS=150_000_000
MAX_EVENTS_PER_BIN=2
PROGRESS_MS=1e-10
ROOT_RESIDUAL_MV=1e-7
MIN_UPWARD_DV=1e-6
NEAR_CUTOFF_MV=.01

@dataclass(frozen=True)
class Profile:
    rtol:float
    atol:tuple
    max_step_ms:float

CANDIDATE=Profile(1e-8,(1e-9,1e-8),.01)
FINER=Profile(1e-10,(1e-11,1e-10),.005)

@dataclass
class WorkBudget:
    deadline:float
    rhs_calls:int=0
    @classmethod
    def start(cls):
        return cls(time.perf_counter()+MAX_CPU_SECONDS)
    def check(self):
        require(time.perf_counter()<self.deadline and self.rhs_calls<=MAX_RHS_CALLS,
                "adaptive_work_budget_exhausted")
    def account_rhs(self):
        self.rhs_calls+=1
        require(self.rhs_calls<=MAX_RHS_CALLS,"adaptive_rhs_budget_exhausted")
        if self.rhs_calls%256==0:self.check()

@dataclass(frozen=True)
class AdaptiveReplay:
    profile:Profile
    events_ms:np.ndarray=field(repr=False)
    common_voltage_mV:np.ndarray=field(repr=False)
    rhs_calls:int=0

def adaptive_replay(trial,parameters,*,passive,profile,budget):
    require(isinstance(trial,SyntheticTrial) and trial.origin=="synthetic" and
            trial.role=="diagnostic_train_only","real_source_not_qualified")
    require(len(trial.command_pA)==NATIVE_SAMPLES and trial.horizon_ms==HORIZON_MS,
            "not_predeclared_long_19000ms_fixture")
    require(profile in (CANDIDATE,FINER),"unregistered_error_control_profile")
    require(isinstance(budget,WorkBudget),"missing_shared_work_budget")
    budget.check();start_calls=budget.rhs_calls
    p=np.asarray(parameters,dtype=np.float64)
    require(p.shape==legacy.DEFAULT.shape and np.isfinite(p).all() and
            np.all(p>=legacy.LOW) and np.all(p<=legacy.HIGH),
            "parameter_outside_original_bounds")
    require(len(passive)==3 and np.isfinite(passive).all() and
            passive[0]>0 and passive[1]>0,"invalid_frozen_passive")
    c,g,el=map(float,passive);vt,delta,reset,a,tauw,b=map(float,p)
    cutoff=legacy.THRESHOLD_MV
    def deriv(v,w,I):
        budget.account_rhs()
        # Continuous unreset extension for root localization; no artificial
        # cutoff clamp on RK stage states. Clipped exp matches legacy ODE.
        e=g*delta*math.exp(max(-50.,min(20.,(v-vt)/delta)))
        out=((-g*(v-el)+e-w+I)/c,(a*(v-el)-w)/tauw)
        require(math.isfinite(out[0]) and math.isfinite(out[1]),"nonfinite_rhs")
        return out
    def crossing(t,y):
        return float(y[0]-cutoff)
    crossing.terminal=True
    crossing.direction=1.
    def checked_dense(sol,I,terminal):
        require(sol.sol is not None and len(sol.t)>=2 and
                np.all(np.diff(sol.t)>0.) and np.isfinite(sol.y).all(),
                "invalid_adaptive_solution_axis")
        # Quarter/mid/three-quarter accepted-step dense samples, plus all
        # accepted endpoints except the separately checked terminal root.
        # A finite sampling guard is deliberately NOT a proof against
        # unresolved grazing or an even number of missed crossings.
        lo=sol.t[:-1];width=np.diff(sol.t)
        times=(lo[:,None]+width[:,None]*np.array([.25,.5,.75])).reshape(-1)
        vals=sol.sol(times)
        ends=sol.y[:,:-1] if terminal else sol.y
        q=np.concatenate((vals,ends),axis=1)
        require(np.isfinite(q).all(),"nonfinite_dense_state")
        require(np.all(q[0]<cutoff),"undetected_above_cutoff_dense_state")
        for j in np.flatnonzero(q[0]>=cutoff-NEAR_CUTOFF_MV):
            dv,_=deriv(float(q[0,j]),float(q[1,j]),I)
            require(dv>0.,"unresolved_nonupward_near_cutoff")
    v=trial.initial_mV;w=0.;events=[]
    common=np.empty(NATIVE_SAMPLES//5,dtype=np.float64);common[0]=v
    for k,current in enumerate(trial.command_pA):
        budget.check()
        I=float(current);elapsed=0.;rem=NATIVE_MS;crossings=0
        while rem>PROGRESS_MS:
            require(v<cutoff and math.isfinite(v) and math.isfinite(w),
                    "invalid_segment_start")
            def rhs(t,y):return deriv(float(y[0]),float(y[1]),I)
            sol=solve_ivp(rhs,(0.,rem),(v,w),method="DOP853",events=crossing,
                          dense_output=True,rtol=profile.rtol,atol=profile.atol,
                          max_step=min(profile.max_step_ms,rem))
            require(sol.success and sol.status in (0,1),"adaptive_solver_failed")
            roots=sol.t_events[0]
            terminal=sol.status==1
            require(len(roots)==int(terminal),"ambiguous_event_count_in_segment")
            checked_dense(sol,I,terminal)
            if not terminal:
                require(abs(float(sol.t[-1])-rem)<=1e-12,"incomplete_native_bin")
                v=float(sol.y[0,-1]);w=float(sol.y[1,-1])
                elapsed+=rem;rem=0.;break
            require(crossings<MAX_EVENTS_PER_BIN,"multiple_event_boundary_ambiguity")
            tau=float(roots[0])
            y=sol.y_events[0][0]
            require(math.isfinite(tau) and PROGRESS_MS<tau<=rem and
                    np.isfinite(y).all() and abs(float(y[0])-cutoff)<=ROOT_RESIDUAL_MV,
                    "adaptive_root_residual_or_nonprogress")
            dv,_=deriv(float(y[0]),float(y[1]),I)
            require(dv>MIN_UPWARD_DV,"unresolved_grazing_crossing")
            elapsed+=tau;rem-=tau
            event_time=k*NATIVE_MS+elapsed
            require(not events or event_time>events[-1],"nonincreasing_event_times")
            if event_time<HORIZON_MS-PROGRESS_MS:events.append(event_time)
            v=reset;w=float(y[1])+b;crossings+=1
        # A root exactly at native-bin boundary is reset before next bin.
        # Residual below PROGRESS_MS is a numerical time-rounding tolerance,
        # not a skipped response window or event removal.
        require(rem>=0. and rem<=PROGRESS_MS,"ambiguous_bin_remainder")
        if (k+1)%5==0 and k+1<NATIVE_SAMPLES:common[(k+1)//5]=v
    require(np.isfinite(common).all(),"nonfinite_common_voltage")
    return AdaptiveReplay(profile,np.asarray(events,dtype=np.float64),common,
                          budget.rhs_calls-start_calls)

def compare_adaptive(candidate,finer):
    require(candidate.profile==CANDIDATE and finer.profile==FINER,
            "wrong_fixed_profiles")
    require(candidate.common_voltage_mV.shape==finer.common_voltage_mV.shape==(NATIVE_SAMPLES//5,)
            and np.isfinite(candidate.common_voltage_mV).all() and
            np.isfinite(finer.common_voltage_mV).all(),"invalid_full_common_grid")
    for x in (candidate,finer):
        require(x.events_ms.ndim==1 and np.isfinite(x.events_ms).all() and
                np.all(x.events_ms>0.) and np.all(x.events_ms<HORIZON_MS) and
                np.all(np.diff(x.events_ms)>0.),"invalid_ordered_event_axis")
    n=len(candidate.events_ms);m=len(finer.events_ms)
    same=n==m
    maxerr=float(np.max(np.abs(candidate.events_ms-finer.events_ms))) if same and n else 0. if same else None
    rmse=float(np.sqrt(np.mean((candidate.common_voltage_mV-finer.common_voltage_mV)**2)))
    return {"candidate_events":n,"finer_events":m,"equal_count":same,
            "max_ordered_event_displacement_ms":maxerr,
            "full_common_voltage_rmse_mV":rmse,
            "candidate_rhs_calls":candidate.rhs_calls,"finer_rhs_calls":finer.rhs_calls,
            "numerically_eligible":bool(same and n>0 and maxerr<=NUMERICAL_EVENT_TOL_MS and
                                        rmse<=NUMERICAL_VOLTAGE_RMSE_MV),
            "long_synthetic_only":True,"single_19s_fixture_only":True,
            "rigorous_crossing_proof":False,"biological_pass":False}
