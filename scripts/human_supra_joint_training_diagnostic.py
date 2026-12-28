"""Synthetic-only prospective joint step-training objective.

No source reader or optimizer execution. Reuse exact legacy event matching,
parameter bounds, seeded search bank and one-second time convention.
Observed-only mask affects training objective, NOT original validation.
"""
from dataclasses import dataclass
import math
import numpy as np
from data.empirical.human_patchseq import additional_active as legacy

def require(ok,why):
    if not ok:raise ValueError(why)

@dataclass(frozen=True)
class Scored:
    level_key:int
    role:str
    origin:str
    score:dict

def synthetic_trial_score(actual_events,predicted_events,actual_common_mV,predicted_common_mV,
                          *,level_key,role,origin):
    require(origin=="synthetic" and role=="train","nontraining_or_real_source_not_qualified")
    require(type(level_key) is int and level_key>0,"invalid_training_level")
    actual=np.asarray(actual_events,dtype=np.float64)
    pred=np.asarray(predicted_events,dtype=np.float64)
    for t,limit_inclusive in ((actual,False),(pred,True)):
        require(t.ndim==1 and np.isfinite(t).all() and np.all(t>0.) and
                np.all(np.diff(t)>0.) and
                np.all(t<=legacy.DURATION_MS if limit_inclusive else t<legacy.DURATION_MS),
                "invalid_step_event_axis")
    va=np.asarray(actual_common_mV,dtype=np.float64)
    vp=np.asarray(predicted_common_mV,dtype=np.float64)
    require(va.shape==vp.shape==(legacy.N_STEPS,) and np.isfinite(va).all()
            and np.isfinite(vp).all(),"invalid_common_voltage_axis")
    # New training-only mask: exactly native-aligned common 0.1-ms points
    # and only observed spikes +/-2 ms, observed voltage below cutoff.
    # Predicted events cannot hide their own voltage error. The original
    # validation's union mask and criteria remain intact.
    grid=np.arange(legacy.N_STEPS)*legacy.DT_MS
    mask=va<legacy.THRESHOLD_MV
    for x in actual:
        lo=np.searchsorted(grid,x-legacy.SPIKE_MASK_MS,side="left")
        hi=np.searchsorted(grid,x+legacy.SPIKE_MASK_MS,side="right")
        mask[lo:hi]=False
    coverage=float(mask.mean())
    rmse=float(np.sqrt(np.mean((va[mask]-vp[mask])**2))) if mask.any() else None
    n=len(actual);m=len(pred)
    count_abs=abs(n-m);presence=(n>0)==(m>0)
    f1=float(legacy.event_f1(actual,pred))
    first=float(abs(actual[0]-pred[0])) if n and m else None
    first_term=min(first/10.,10.) if first is not None else (0. if n==m==0 else 10.)
    terms={"normalized_count":count_abs/max(3,n),"event_loss":1.-f1,
           "first_term":first_term,"voltage_term":None if rmse is None else rmse/5.}
    loss=sum(terms.values()) if rmse is not None else None
    count_ok=count_abs<=max(2,.2*n)
    latency_ok=bool(n==m==0 or first is not None and first<=10.)
    coverage_ok=coverage>=.5
    voltage_ok=coverage_ok and rmse is not None and rmse<=5.
    eligibility=presence and count_ok and latency_ok and f1>=.5 and voltage_ok
    return Scored(level_key,role,origin,{"objective":loss,"terms":terms,
        "actual_count":n,"predicted_count":m,"presence_ok":bool(presence),
        "count_ok":bool(count_ok),"event_f1_5ms":f1,
        "first_error_conditional_ms":first,"first_ok":latency_ok,
        "subthreshold_rmse_mV":rmse,"coverage":coverage,"coverage_ok":bool(coverage_ok),
        "joint_training_checks":bool(eligibility),"training_only":True})

def summarize_candidate(rows,*,locked_train_levels,locked_high_train_levels):
    require(type(locked_train_levels) is tuple and tuple(sorted(set(locked_train_levels)))==locked_train_levels
            and bool(locked_train_levels),"invalid_training_lock")
    require(type(locked_high_train_levels) is tuple and bool(locked_high_train_levels)
            and set(locked_high_train_levels)<=set(locked_train_levels),"invalid_high_training_lock")
    require(rows and all(isinstance(r,Scored) and r.origin=="synthetic" and r.role=="train"
                        and r.level_key in locked_train_levels for r in rows),
            "nontraining_or_real_source_not_qualified")
    keys=[r.level_key for r in rows];require(set(keys)==set(locked_train_levels),"missing_locked_training_group")
    scores=[r.score for r in rows]
    high_spiking=sum(r.score["actual_count"]>0 for r in rows if r.level_key in locked_high_train_levels)
    silent=sum(s["actual_count"]==0 for s in scores)
    firing=sum(s["actual_count"]>0 for s in scores)
    def mean(k):
        values=[s[k] for s in scores]
        return float(legacy.level_balanced_mean(values,keys)) if None not in values else None
    objective=mean("objective")
    count_guard=all(s["presence_ok"] and s["count_ok"] and s["coverage_ok"] for s in scores)
    eligible=bool(count_guard and high_spiking and silent and firing and
                  all(s["joint_training_checks"] for s in scores) and objective is not None)
    return {"group_balanced_objective":objective,"count_presence_coverage_guard":bool(count_guard),
            "all_joint_training_checks":eligible,"training_high_spiking":int(high_spiking),
            "training_spiking":int(firing),"training_silent":int(silent),
            "training_only":True,"original_validation_pass":False}

def fixed_global_bank():
    rng=np.random.default_rng(legacy.SEED)
    return np.vstack([legacy.DEFAULT,rng.uniform(legacy.LOW,legacy.HIGH,
                                (legacy.SEARCH_COUNT,len(legacy.NAMES)))])

def fixed_refine_bank(center):
    p=np.asarray(center,dtype=np.float64)
    require(p.shape==legacy.DEFAULT.shape and np.all(p>=legacy.LOW) and np.all(p<=legacy.HIGH),
            "invalid_frozen_center")
    rng=np.random.default_rng(legacy.SEED)
    rng.uniform(legacy.LOW,legacy.HIGH,(legacy.SEARCH_COUNT,len(legacy.NAMES)))
    noise=rng.uniform(-.15,.15,(legacy.REFINE_COUNT,len(legacy.NAMES)))*(legacy.HIGH-legacy.LOW)
    return np.vstack([p,np.clip(p+noise,legacy.LOW+1e-8,legacy.HIGH-1e-8)])

def nonbound(p):
    x=np.asarray(p,dtype=np.float64)
    return bool(x.shape==legacy.DEFAULT.shape and np.isfinite(x).all() and
                np.all(x-legacy.LOW>=1e-6) and np.all(legacy.HIGH-x>=1e-6))

def coarse_center(parameters,metrics):
    require(len(parameters)==len(metrics)==legacy.SEARCH_COUNT+1,"wrong_fixed_global_budget")
    eligible=[i for i,(p,m) in enumerate(zip(parameters,metrics))
              if nonbound(p) and m["count_presence_coverage_guard"] and
              m["group_balanced_objective"] is not None and
              m["training_high_spiking"]>0 and m["training_silent"]>0]
    return min(eligible,key=lambda i:(metrics[i]["group_balanced_objective"],i)) if eligible else None

def final_selection(parameters,metrics,default_objective):
    require(len(parameters)==len(metrics)==legacy.SEARCH_COUNT+legacy.REFINE_COUNT+2,
            "wrong_fixed_combined_budget")
    require(default_objective is None or math.isfinite(default_objective),"invalid_default_objective")
    if default_objective is None or default_objective<=0:
        return {"status":"abstain_default_nonvacuity","index":None,"training_only":True}
    feasible=[i for i,(p,m) in enumerate(zip(parameters,metrics))
              if nonbound(p) and m["all_joint_training_checks"] and
              m["group_balanced_objective"] is not None and
              m["group_balanced_objective"]<=.9*default_objective]
    if not feasible:return {"status":"abstain_no_feasible_training_candidate","index":None,"training_only":True}
    i=min(feasible,key=lambda j:(metrics[j]["group_balanced_objective"],j))
    return {"status":"synthetic_training_candidate_only","index":i,
            "training_only":True,"original_validation_pass":False,"model_promotion":False}
