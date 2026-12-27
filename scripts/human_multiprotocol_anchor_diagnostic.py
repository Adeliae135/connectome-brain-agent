"""Synthetic-only variable-current training-anchor diagnostics.

No raw reader, optimizer, model promotion, or replacement for the original
long-square heldout gate. Existing 0.1-ms AdEx equation is reused here only
to test first-event mechanics and proper-score extension to variable horizon.
"""
from __future__ import annotations
from dataclasses import dataclass, field
from collections import defaultdict
import hashlib
import math
import struct
import numpy as np
from data.empirical.human_patchseq import additional_active as model

MAX_NATIVE_SAMPLES=100_000
MAX_ENSEMBLE=128
ANCHORS=("short_square","ramp")
PROTOCOLS=(*ANCHORS,"long_square")
MIN_ANCHOR_REPEATS=4
CURRENT_UNIT={"A":1e12,"pA":1.0}

def require(condition,reason):
    if not condition:
        raise ValueError(reason)

@dataclass(frozen=True)
class Command:
    protocol:str
    native_dt_ms:float
    waveform_sha256:str
    native_pA:np.ndarray=field(repr=False)
    solver_pA:np.ndarray=field(repr=False)
    horizon_ms:float
    charge_pA_ms:float
    origin:str="synthetic"

def prepare_synthetic_command(protocol,native_current,native_dt_ms,*,unit,origin):
    """Normalize a complete synthetic onset-to-fixed-horizon current only.

    Require explicit units, aligned integral native/solver sample ratio.
    Average native piecewise-constant samples, preserving charge, not peak
    equality or nonlinear fidelity. A real adapter must separately verify
    stimulus timing, edge alignment and smaller-dt convergence.
    """
    require(origin=="synthetic","real_source_not_qualified")
    require(protocol in PROTOCOLS and unit in CURRENT_UNIT,"unknown_protocol_or_units")
    require(type(native_dt_ms) in (int,float) and math.isfinite(native_dt_ms)
            and native_dt_ms>0,"invalid_native_dt")
    require(type(native_current) is np.ndarray and native_current.dtype.kind in ("i","u","f")
            and native_current.ndim==1 and 1<=native_current.size<=MAX_NATIVE_SAMPLES,
            "invalid_native_command")
    require(np.isfinite(native_current).all(),"nonfinite_current")
    native=np.asarray(native_current,dtype=np.float64)*CURRENT_UNIT[unit]
    require(np.isfinite(native).all() and np.max(np.abs(native))<=10000.,
            "synthetic_current_outside_bound")
    ratio=model.DT_MS/native_dt_ms
    require(math.isfinite(ratio) and 1<=ratio<=MAX_NATIVE_SAMPLES,
            "unaligned_native_solver_grid")
    n=int(round(ratio))
    require(n>=1 and abs(ratio-n)<=1e-10 and native.size%n==0,
            "unaligned_native_solver_grid")
    solver=native.reshape(-1,n).mean(axis=1)
    q_native=math.fsum(map(float,native))*native_dt_ms
    q_solver=math.fsum(map(float,solver))*model.DT_MS
    total_abs=math.fsum(map(float,np.abs(native)))*native_dt_ms
    require(abs(q_native-q_solver)<=1e-10*max(1.,total_abs),
            "charge_rebin_not_conserved")
    native=np.ascontiguousarray(native,dtype="<f8");solver=np.ascontiguousarray(solver)
    # Digest independent of protocol label; a conflicting role/label for
    # physically identical native commands must stop, not split repetitions.
    h=hashlib.sha256(b"adelie-synthetic-native-command-v1\0"+struct.pack("<dQ",float(native_dt_ms),native.size)+native.tobytes()).hexdigest()
    native.setflags(write=False);solver.setflags(write=False)
    return Command(protocol,float(native_dt_ms),h,native,solver,
                   solver.size*model.DT_MS,float(q_native))

def lock_roles(items):
    """Private metadata-only waveform-group lock before any outcomes."""
    groups={}
    for command,role in items:
        require(isinstance(command,Command) and command.origin=="synthetic",
                "real_source_not_qualified")
        permitted=("anchor_train",) if command.protocol in ANCHORS else ("long_train","long_holdout")
        require(role in permitted,"invalid_protocol_role")
        entry=(command.protocol,role)
        require(command.waveform_sha256 not in groups or groups[command.waveform_sha256]==entry,
                "conflicting_duplicate_waveform_group")
        groups[command.waveform_sha256]=entry
    require(bool(groups),"no_command_groups")
    return groups

def first_event_bank(command,parameters,*,passive,initial_mV):
    """First-event-only reference on variable current; reset/b irrelevant."""
    require(isinstance(command,Command) and command.origin=="synthetic",
            "real_source_not_qualified")
    p=np.asarray(parameters,dtype=np.float64)
    require(p.ndim==2 and 1<=p.shape[0]<=MAX_ENSEMBLE and p.shape[1]==len(model.NAMES)
            and np.isfinite(p).all() and np.all(p>=model.LOW) and np.all(p<=model.HIGH),
            "invalid_first_event_parameter_bank")
    require(len(passive)==3 and np.isfinite(passive).all() and passive[0]>0 and passive[1]>0,
            "invalid_frozen_passive")
    require(type(initial_mV) in (int,float) and math.isfinite(initial_mV)
            and initial_mV<model.THRESHOLD_MV,"invalid_pre_step_voltage")
    vt,delta,_,a,tauw,_=(p[:,k] for k in range(len(model.NAMES)))
    c,g,el=passive
    v=np.full(len(p),float(initial_mV));w=np.zeros_like(v)
    first=np.full(v.shape,np.nan)
    for k,cur in enumerate(command.solver_pA):
        alive=np.isnan(first)
        if not alive.any():break
        exp=g*delta*np.exp(np.clip((v-vt)/delta,-50.,20.))
        nxt=v+model.DT_MS*(-g*(v-el)+exp-w+cur)/c
        new_w=w+model.DT_MS*(a*(v-el)-w)/tauw
        require(np.isfinite(nxt[alive]).all() and np.isfinite(new_w[alive]).all(),
                "nonfinite_first_event_state")
        crossed=alive&(nxt>=model.THRESHOLD_MV)
        first=np.where(crossed,(k+1)*model.DT_MS,first)
        # Latch first event: do not score post-event reset or spike-triggered b.
        v=np.where(alive,np.where(crossed,model.THRESHOLD_MV,nxt),v)
        w=np.where(alive,new_w,w)
    return first

def event_input_features(command,first_ms):
    """Protocol-specific onset input, not equilibrium rheobase.

    Current at an exact boundary is the preceding delivered interval,
    not a future sample. Charge integrates only up to the event time.
    """
    require(command.origin=="synthetic","real_source_not_qualified")
    if first_ms is None:
        return {"event":False,"latency_ms":None,"delivered_current_pA":None,
                "charge_to_event_pA_ms":None}
    require(type(first_ms) in (float,int) and math.isfinite(first_ms)
            and 0<first_ms<=command.horizon_ms,"invalid_causal_event_time")
    x=first_ms/command.native_dt_ms
    idx=max(0,min(len(command.native_pA)-1,math.ceil(x-1e-10)-1))
    charge=math.fsum(map(float,command.native_pA[:idx]))*command.native_dt_ms
    within=first_ms-idx*command.native_dt_ms
    require(-1e-10<=within<=command.native_dt_ms+1e-10,"unaligned_event_time")
    charge+=float(command.native_pA[idx])*min(command.native_dt_ms,max(0.,within))
    return {"event":True,"latency_ms":float(first_ms),
            "delivered_current_pA":float(command.native_pA[idx]),
            "charge_to_event_pA_ms":float(charge)}

def valid_event_count(first,count,horizon,complete):
    require(complete is True,"incomplete_event_observation")
    require(type(count) is int and 0<=count<=100_000,"invalid_event_count")
    require((first is None)==(count==0),"incoherent_event_count")
    if first is not None:
        require(type(first) in (int,float) and math.isfinite(first) and
                0<=first<=horizon,"invalid_event_time")
    return first,count

def proper_scores(pred_events,pred_counts,observed_event,observed_count,*,horizon_ms,
                  observed_complete,ensemble_complete):
    """Exact censor-aware IBS + endpoint Brier + count CRPS, variable horizon.

    Scores belong to separate probability endpoint, never deterministic
    long-square pass. All trajectories complete or abstain; None=silence.
    """
    require(type(horizon_ms) in (int,float) and math.isfinite(horizon_ms)
            and 0<horizon_ms<=10_000,"invalid_horizon")
    require(ensemble_complete is True and type(pred_events) in (tuple,list)
            and type(pred_counts) in (tuple,list)
            and len(pred_events)==len(pred_counts) and 1<=len(pred_events)<=MAX_ENSEMBLE,
            "incomplete_or_invalid_ensemble")
    y,n=valid_event_count(observed_event,observed_count,horizon_ms,observed_complete)
    v=[valid_event_count(t,k,horizon_ms,ensemble_complete) for t,k in zip(pred_events,pred_counts)]
    knots=sorted({0.,float(horizon_ms),*(t for t,_ in v if t is not None),
                  *([] if y is None else [y])})
    terms=[]
    for left,right in zip(knots,knots[1:]):
        f=sum(t is not None and t<=left for t,_ in v)/len(v)
        target=float(y is not None and y<=left)
        terms.append((right-left)*(f-target)**2)
    probability=sum(t is not None for t,_ in v)/len(v)
    counts=[k for _,k in v]
    crps=math.fsum(abs(k-n) for k in counts)/len(counts)-(
        .5*math.fsum(abs(a-b) for a in counts for b in counts)/len(counts)**2)
    return {"first_event_ibs":math.fsum(terms)/horizon_ms,
            "any_event_brier":(probability-float(y is not None))**2,
            "count_crps":float(crps)}

@dataclass(frozen=True)
class AnchorObservation:
    command:Command
    first_ms:float|None
    count:int
    complete:bool

def anchor_support(locked,observations):
    """Training-only identifiability eligibility, no optimization.

    A complete anchor group requires minimum repeats and each anchor protocol
    needs unanimous silent and firing groups. Mixed groups remain in proper
    scores, not relabeled. No long-square outcome accepted in this stage.
    """
    groups=defaultdict(list)
    for item in observations:
        c=item.command
        require(c.origin=="synthetic" and c.protocol in ANCHORS and
                locked.get(c.waveform_sha256)==(c.protocol,"anchor_train"),
                "not_locked_training_anchor")
        first,count=valid_event_count(item.first_ms,item.count,c.horizon_ms,item.complete)
        groups[(c.protocol,c.waveform_sha256)].append(first is not None)
    expected={(protocol,key) for key,(protocol,role) in locked.items() if role=="anchor_train"}
    require(set(groups)==expected,"missing_or_unlocked_training_group")
    support={}
    for protocol in ANCHORS:
        rows=[v for (p,_),v in groups.items() if p==protocol]
        enough=all(len(v)>=MIN_ANCHOR_REPEATS for v in rows)
        support[protocol]={"groups":len(rows),
                           "unanimous_silent":sum(not any(v) for v in rows),
                           "unanimous_firing":sum(all(v) for v in rows),
                           "mixed":sum(any(v) and not all(v) for v in rows),
                           "repeat_coverage_ok":bool(rows and enough)}
    eligible=all(x["repeat_coverage_ok"] and x["unanimous_silent"]>0
                 and x["unanimous_firing"]>0 for x in support.values())
    return {"support":support,"status":"synthetic_anchor_eligible" if eligible else
            "insufficient_training_protocol_repeat_or_silent_firing_support",
            "real_fit_qualified":False,"long_square_gate_changed":False}
