"""Prospective point-neuron hypothesis: rest-zero persistent inward current.

This is an engineering phenomenological hypothesis, not an identified ion
channel or a production runtime replacement. The existing six-parameter
AdEx is exactly nested at conductance zero.
"""
from __future__ import annotations

import numpy as np

from . import additional_active as m
from . import l1_voltage_calibration as v
from .acquire import _require

NAMES=(*m.NAMES,"persistent_inward_conductance_nS")
LOW=np.r_[m.LOW,0.]
HIGH=np.r_[m.HIGH,2.]
DEFAULT=np.r_[m.DEFAULT,0.]
REVERSAL_MV=50.
HALF_MV=-45.
SLOPE_MV=5.


def activation(x):
    return 1/(1+np.exp(np.clip((HALF_MV-x)/SLOPE_MV,-50.,50.)))


def inward_current(voltage,rest,conductance):
    """Zero below/at frozen rest; bounded conductance, fixed activation."""
    return conductance*np.maximum(0.,activation(voltage)-activation(rest))*(REVERSAL_MV-voltage)


def simulate(parameters,rows,*,record=False,passive):
    p=np.asarray(parameters,dtype=np.float64)
    _require(p.ndim==2 and p.shape[1]==len(NAMES) and len(p)>0 and np.isfinite(p).all() and rows,
             "invalid model batch")
    vt,delta,reset,a,tauw,b,gp=(p[:,k,None] for k in range(len(NAMES)))
    _require((delta>0).all() and (tauw>0).all() and (a>=0).all() and (b>=0).all()
             and (gp>=0).all() and (gp<=HIGH[-1]).all(),"invalid extended parameters")
    c,g,el=passive
    _require(np.isfinite(passive).all() and c>0 and g>0,"invalid passive parameters")
    cur=np.array([o.holding_pA+o.level_key/1000 for o in rows])[None,:]
    voltage=np.broadcast_to(np.array([o.initial_mV for o in rows]),(len(p),len(rows))).copy()
    w=np.zeros_like(voltage)
    counts=np.zeros(voltage.shape,dtype=np.int32)
    first=np.full(voltage.shape,np.nan)
    bins=np.zeros((10,*voltage.shape),dtype=np.int32)
    trace=np.empty((m.N_STEPS+1,*voltage.shape)) if record else None
    events=np.zeros((m.N_STEPS,*voltage.shape),dtype=bool) if record else None
    if record: trace[0]=voltage
    for k in range(m.N_STEPS):
        exp=g*delta*np.exp(np.clip((voltage-vt)/delta,-50.,20.))
        extra=inward_current(voltage,el,gp)
        next_v=voltage+m.DT_MS*(-g*(voltage-el)+exp-w+cur+extra)/c
        w=w+m.DT_MS*(a*(voltage-el)-w)/tauw
        cross=next_v>=m.THRESHOLD_MV
        voltage=np.where(cross,reset,next_v)
        w=np.where(cross,w+b,w)
        counts+=cross
        first=np.where(cross&np.isnan(first),(k+1)*m.DT_MS,first)
        bins[min(9,k//1000)]+=cross
        if record:
            trace[k+1]=voltage
            events[k]=cross
    _require(np.isfinite(voltage).all() and np.isfinite(w).all(),"nonfinite numerical state")
    return counts,first,bins,trace,events


def training_loss(parameters,rows,*,train_levels,passive):
    """Exact same objective as prior voltage-aware fit, with new simulator."""
    _require(rows and all(o.level_key in train_levels for o in rows),"heldout response in optimizer")
    params=np.asarray(parameters,dtype=np.float64)
    lattice=np.arange(0,m.N_STEPS,v.SAMPLE_STRIDE)*m.DT_MS
    prepared=[]
    for o in rows:
        mask=v.training_voltage_mask(o,lattice)
        _require(mask.mean()>=.5,"insufficient fixed training voltage coverage")
        prepared.append((mask,np.interp(lattice,o.sample_times_ms,o.response_mV)))
    true_counts=np.array([len(o.spikes_ms) for o in rows])
    true_first=np.array([o.spikes_ms[0] if len(o.spikes_ms) else np.nan for o in rows])
    true_bins=np.stack([np.histogram(o.spikes_ms,bins=np.linspace(0,1000,11))[0] for o in rows],axis=1)
    denom=np.maximum(true_counts,3)
    levels=[o.level_key for o in rows]
    batch_size=min(v.BATCH,max(1,v.MAX_TRACE_BYTES//((m.N_STEPS+1)*len(rows)*8)))
    losses=[]
    for start in range(0,len(params),batch_size):
        counts,first,bins,trace,_=simulate(params[start:start+batch_size],rows,record=True,passive=passive)
        count_error=np.abs(counts-true_counts)/denom
        bin_error=np.abs(bins-true_bins[:,None,:]).sum(axis=0)/denom
        both=np.isfinite(first)&np.isfinite(true_first)
        same=np.isfinite(first)==np.isfinite(true_first)
        latency=np.where(both,np.minimum(np.abs(first-true_first)/50.,2.),np.where(same,0.,2.))
        tight=np.where(both,np.minimum(np.abs(first-true_first)/v.LATENCY_SCALE_MS,v.LATENCY_CAP),
                       np.where(same,0.,v.LATENCY_CAP))
        sampled=trace[:-1:v.SAMPLE_STRIDE]
        voltage=np.stack([np.sqrt(np.mean((sampled[mask,:,j]-target[mask,None])**2,axis=0))
                          for j,(mask,target) in enumerate(prepared)],axis=1)
        losses.append(m.level_balanced_mean(count_error+.5*bin_error+.5*latency+
                         v.VOLTAGE_WEIGHT*voltage/v.VOLTAGE_SCALE_MV+v.LATENCY_WEIGHT*tight,levels))
    return np.concatenate(losses)


def fit_train(rows,*,train_levels,passive):
    _require(tuple(sorted({o.level_key for o in rows}))==tuple(train_levels),"missing training level; no reassignment")
    # Use the exact same first-six global draws and local noise stream as
    # voltage-aware AdEx. Separate seed for the additional parameter.
    rng=np.random.default_rng(m.SEED)
    g_rng=np.random.default_rng(m.SEED+1)
    base=rng.uniform(m.LOW,m.HIGH,(m.SEARCH_COUNT,len(m.NAMES)))
    candidates=np.vstack([DEFAULT,np.column_stack([base,g_rng.uniform(LOW[-1],HIGH[-1],m.SEARCH_COUNT)])])
    loss=training_loss(candidates,rows,train_levels=train_levels,passive=passive)
    best=candidates[int(np.argmin(loss))]
    noise=np.column_stack([rng.uniform(-.15,.15,(m.REFINE_COUNT,len(m.NAMES)))*(m.HIGH-m.LOW),
                           g_rng.uniform(-.15,.15,m.REFINE_COUNT)*(HIGH[-1]-LOW[-1])])
    local=np.clip(best+noise,LOW+1e-8,HIGH-1e-8)
    more=np.vstack([best,local])
    scores=training_loss(more,rows,train_levels=train_levels,passive=passive)
    return more[int(np.argmin(scores))],float(np.min(scores)),float(loss[0])


def compare(parameters,rows,*,passive):
    _,_,_,trace,events=simulate(np.asarray(parameters)[None,:],rows,record=True,passive=passive)
    results=[]
    for j,o in enumerate(rows):
        actual=o.spikes_ms
        predicted=(np.flatnonzero(events[:,0,j])+1)*m.DT_MS
        first_error=float(abs(actual[0]-predicted[0])) if len(actual) and len(predicted) else None
        mask=np.ones(len(o.sample_times_ms),dtype=bool)
        for t in np.concatenate([actual,predicted]):
            mask&=np.abs(o.sample_times_ms-t)>m.SPIKE_MASK_MS
        reconstructed=np.interp(o.sample_times_ms,np.arange(m.N_STEPS+1)*m.DT_MS,trace[:,0,j])
        rmse=float(np.sqrt(np.mean((reconstructed[mask]-o.response_mV[mask])**2))) if mask.any() else None
        results.append({"step_pA":o.level_key/1000,"sweep_number":o.sweep_number,
                        "actual_spike_count":len(actual),"predicted_spike_count":len(predicted),
                        "count_absolute_error":abs(len(actual)-len(predicted)),
                        "first_spike_abs_error_ms":first_error,"event_f1_5ms":m.event_f1(actual,predicted),
                        "subthreshold_rmse_mV":rmse,"subthreshold_coverage":float(mask.mean())})
    return results
