"""Synthetic model-expressiveness and original optimizer diagnostic.

Exact project reference functions are parsed from pinned source text, no imports
from data acquisition modules. No real electrophysiology or network access.
"""
import ast
import hashlib
import json
import math
from pathlib import Path
from types import SimpleNamespace
import unittest

import numpy as np

DT=.1
N=10000
PASSIVE=(50.,3.,-65.)
DEFAULT=np.array([-50.,2.,-65.,2.,100.,20.])
OFFGRID=np.array([-54.,1.3,-61.,1.1,170.,35.])
LOW=np.array([-62.,.5,-80.,0.,20.,0.])
HIGH=np.array([-35.,4.,-45.,5.,400.,120.])
LEVELS=tuple(range(10,121,10))
HOLD=tuple(k for i,k in enumerate(LEVELS) if i in (1,4,7,10))
TRAIN=tuple(k for k in LEVELS if k not in HOLD)
PINS={
    "additional_active.py":"bb6b15afc97e8516ae1d06f8b1acd501cce7a962",
    "l1_voltage_calibration.py":"a8ccdc480a68bb276f49639bf617912c577f79be",
    "l1_active_calibration.py":"0a870d761e540c31f684c1557d4f86260b43c62c",
}


def require(condition,message):
    if not condition:
        raise ValueError(message)


def load_reference(texts):
    require(set(texts)==set(PINS),"incorrect source selection")
    for name,text in texts.items():
        b=text.encode("utf-8")
        require(hashlib.sha1(b"blob "+str(len(b)).encode()+b"\0"+b).hexdigest()==PINS[name],
                "reference source pin mismatch")

    def extract(name,funcs,ns):
        nodes=[n for n in ast.parse(texts[name]).body if isinstance(n,ast.FunctionDef) and n.name in funcs]
        require(len(nodes)==len(funcs),"missing pinned function")
        exec(compile(ast.Module(body=nodes,type_ignores=[]),"<pinned:"+name+">","exec"),ns)

    ref=dict(np=np,_require=require,NAMES=tuple(range(6)),PASSIVE=PASSIVE,
             DT_MS=DT,N_STEPS=N,THRESHOLD_MV=-20.,SPIKE_MASK_MS=2.)
    extract("additional_active.py",("holding_balance","simulate","level_balanced_mean","event_f1","compare"),ref)

    # Exact optimizer constants from pinned reference source; avoid any downloader imports.
    model=SimpleNamespace(**{k:ref[k] for k in ("simulate","level_balanced_mean","DT_MS","N_STEPS","SPIKE_MASK_MS")},
                          NAMES=ref["NAMES"],DEFAULT=DEFAULT,LOW=LOW,HIGH=HIGH,
                          SEED=20261223,SEARCH_COUNT=256,REFINE_COUNT=128)
    opt=dict(np=np,_require=require,model=model,BATCH=32,MAX_TRACE_BYTES=64_000_000,
             SAMPLE_STRIDE=10,VOLTAGE_WEIGHT=.5,VOLTAGE_SCALE_MV=5.,LATENCY_WEIGHT=.5,
             LATENCY_SCALE_MS=10.,LATENCY_CAP=5.)
    extract("l1_voltage_calibration.py",("training_voltage_mask","weighted_level_mean",
                                       "voltage_training_loss","fit_voltage"),opt)
    gate={}
    extract("l1_active_calibration.py",("acceptance",),gate)
    return ref,opt,gate["acceptance"]


def inputs(levels):
    return [SimpleNamespace(sweep_number=i,level_key=k*1000,holding_pA=0.,initial_mV=-65.)
            for i,k in enumerate(levels)]


def synthetic_rows(ref,p,levels):
    rows=inputs(levels)
    _,_,_,trace,events=ref["simulate"](p[None,:],rows,passive=PASSIVE,record=True)
    for i,r in enumerate(rows):
        r.sample_times_ms=np.arange(N)*DT
        r.response_mV=trace[:-1,0,i].copy()
        r.spikes_ms=(np.flatnonzero(events[:,0,i])+1)*DT
    return rows


def score_rows(ref,gate,p,rows):
    out=ref["compare"](p,rows,passive=PASSIVE)
    return [{"metrics":r,"criteria":gate(r)} for r in out]


def realizable(ref,opt,gate,truth):
    train=synthetic_rows(ref,truth,TRAIN)
    keys=tuple(k*1000 for k in TRAIN)
    oracle_train=float(opt["voltage_training_loss"](truth[None,:],train,train_levels=keys,passive=PASSIVE)[0])
    selected,loss,default_loss=opt["fit_voltage"](train,train_levels=keys,passive=PASSIVE)
    selected=selected.copy()  # freeze prior to generating heldout outcomes
    held=synthetic_rows(ref,truth,HOLD)
    oracle=score_rows(ref,gate,truth,held)
    fitted=score_rows(ref,gate,selected,held)
    def counts(rs):
        return {"passed":sum(c["criteria"]["pass"] for c in rs),
                "spiking":sum(c["metrics"]["actual_spike_count"]>0 for c in rs),
                "spiking_passed":sum(c["criteria"]["pass"] and c["metrics"]["actual_spike_count"]>0 for c in rs),
                "missed_firing":sum(c["metrics"]["actual_spike_count"]>0 and c["metrics"]["predicted_spike_count"]==0 for c in rs),
                "false_firing":sum(c["metrics"]["actual_spike_count"]==0 and c["metrics"]["predicted_spike_count"]>0 for c in rs)}
    return {"truth":truth.tolist(),"selected":selected.tolist(),
            "oracle_training_loss":oracle_train,"selected_training_loss":loss,"default_training_loss":default_loss,
            "train_levels_pA":list(TRAIN),"heldout_levels_pA":list(HOLD),
            "oracle":oracle,"fitted":fitted,"oracle_summary":counts(oracle),"fitted_summary":counts(fitted)}


def two_compartment(levels,initial_dendrites,dt=DT,n=N):
    """Fixed two-compartment synthetic ground truth; no fit."""
    require(dt==DT and n==N,"predeclared numerical settings differ")
    p=DEFAULT
    vt,delta,reset,a,tauw,b=p
    c,g,el=PASSIVE
    cd,gd,gc=100.,2.,4.
    drive=np.broadcast_to(np.array(levels,dtype=float),(len(initial_dendrites),len(levels)))
    v=np.full(drive.shape,-65.)
    vd=np.broadcast_to(np.array(initial_dendrites,dtype=float)[:,None],drive.shape).copy()
    w=np.zeros_like(v)
    states=np.empty((3,N+1,*v.shape))
    states[:,0]=np.stack([v,vd,w])
    events=np.zeros((N,*v.shape),dtype=bool)
    for k in range(N):
        coupling=gc*(vd-v)
        exp=g*delta*np.exp(np.clip((v-vt)/delta,-50.,20.))
        nxt=v+DT*(-g*(v-el)+exp-w+drive+coupling)/c
        dnext=vd+DT*(-gd*(vd-el)-coupling)/cd
        wn=w+DT*(a*(v-el)-w)/tauw
        cross=nxt>=-20.
        v=np.where(cross,reset,nxt)
        vd=dnext
        w=np.where(cross,wn+b,wn)
        events[k]=cross
        states[:,k+1]=np.stack([v,vd,w])
    require(np.isfinite(states).all(),"nonfinite synthetic two-compartment state")
    return states,events


def count_interval(n):
    require(type(n) is int and n>=0,"invalid spike count")
    tol=max(2.,.2*n)
    return max(0,math.ceil(n-tol)),math.floor(n+tol)


def collision(e1,e2):
    a,b=len(e1),len(e2)
    f1=float(e1[0]) if a else None
    f2=float(e2[0]) if b else None
    diff=abs(f1-f2) if a and b else None
    presence=bool(a)!=bool(b)
    interval1,interval2=count_interval(a),count_interval(b)
    return {"spike_counts":[a,b],"first_ms":[f1,f2],"both_fired_first_difference_ms":diff,
            "presence_mismatch":presence,
            "first_gate_impossible_for_identical_prediction":bool(presence or (diff is not None and diff>20.)),
            "count_intervals":[list(interval1),list(interval2)],
            "count_gate_impossible_for_identical_prediction":max(interval1[0],interval2[0])>min(interval1[1],interval2[1])}


def collisions(ref):
    levels=LEVELS
    hidden=(-80.,-50.)
    state,event=two_compartment(levels,hidden)
    again,again_event=two_compartment(levels,hidden)
    require(np.array_equal(state,again) and np.array_equal(event,again_event),"ground truth nonreproducible")
    _,_,_,point,point_e=ref["simulate"](DEFAULT[None,:],inputs(levels+levels),passive=PASSIVE,record=True)
    k=len(levels)
    require(np.array_equal(point[:,:,:k],point[:,:,k:])
            and np.array_equal(point_e[:,:,:k],point_e[:,:,k:]),"identical point inputs diverged")
    records=[]
    for i,current in enumerate(levels):
        e=[(np.flatnonzero(event[:,j,i])+1)*DT for j in range(2)]
        result=collision(*e)
        result["step_pA"]=current
        records.append(result)
    return {"fixed_observable_pairs":len(records),"latent_dendrite_initial_mV":list(hidden),
            "point_identical_voltage_event_pairs":len(records),"two_compartment_repeat_exact":True,
            "first_gate_impossible_pairs":sum(r["first_gate_impossible_for_identical_prediction"] for r in records),
            "count_gate_impossible_pairs":sum(r["count_gate_impossible_for_identical_prediction"] for r in records),
            "pairs":records}


def run(texts):
    ref,opt,gate=load_reference(texts)
    return {"status":"synthetic_only","model_promotion":False,"human_waveform_count":0,
            "positive_controls":[realizable(ref,opt,gate,truth) for truth in (DEFAULT,OFFGRID)],
            "reduced_input_collision":collisions(ref)}


class Synthetic(unittest.TestCase):
    def test_count_interval(self):
        self.assertEqual(count_interval(0),(0,2))
        self.assertEqual(count_interval(10),(8,12))
        self.assertEqual(count_interval(21),(17,25))
        self.assertTrue(collision([],np.arange(5.))["count_gate_impossible_for_identical_prediction"])

    def test_first_gate_exact_boundary(self):
        self.assertFalse(collision([10.],[30.])["first_gate_impossible_for_identical_prediction"])
        self.assertTrue(collision([10.],[30.1])["first_gate_impossible_for_identical_prediction"])
        self.assertTrue(collision([], [10.])["first_gate_impossible_for_identical_prediction"])
        self.assertFalse(collision([], [])["first_gate_impossible_for_identical_prediction"])

    def test_compartment_same_initial_state(self):
        states,e=two_compartment((40.,),(-65.,-65.))
        self.assertTrue(np.array_equal(states[:,:,0,:],states[:,:,1,:]))
        self.assertTrue(np.array_equal(e[:,0,:],e[:,1,:]))

    def test_frozen_partition(self):
        self.assertEqual(set(TRAIN)|set(HOLD),set(LEVELS))
        self.assertFalse(set(TRAIN)&set(HOLD))
        self.assertEqual(HOLD,(20,50,80,110))


if __name__=="__main__":
    import sys
    if sys.argv[1:]==["--self-test"]:
        unittest.main(argv=[sys.argv[0]])
    elif len(sys.argv)==3 and sys.argv[1]=="--reference-root":
        root=Path(sys.argv[2])/"data/empirical/human_patchseq"
        print(json.dumps(run({k:(root/k).read_text(encoding="utf-8") for k in PINS}),
                         indent=2,allow_nan=False))
    else:
        raise SystemExit("use --self-test or --reference-root PATH")
