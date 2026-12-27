"""Preregistered synthetic optimizer search comparison; no human data.

Exact pinned empirical reference functions; no network or acquisition imports.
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
LEVELS=tuple(range(15,126,10))
TRAIN=(15,45,55,85,95,125)
VALIDATION=(25,65,105)
TEST=(35,75,115)
TRUTHS=np.array([[-56,1.,-70,.7,60,15],[-48,3.1,-60,3.2,210,55],[-53,2.7,-59,.4,275,10],[-59,.8,-72,4.1,80,70],[-46,3.6,-64,1.6,340,90],[-52,1.8,-67,2.6,145,45]],dtype=float)
FRACTIONS=(.15,.10,.075,.05,.025,.0125,.00625,.003125)
PAIR_DIMS=((0,1),(2,5),(3,4))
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



def pattern_proposals(p,round_index):
    """Exactly 12 axial and 4 fixed cyclic diagonal proposals."""
    require(type(round_index) is int and 0<=round_index<len(FRACTIONS),"invalid round")
    p=np.asarray(p,dtype=float)
    require(p.shape==(6,) and np.isfinite(p).all() and np.all(LOW<=p) and np.all(p<=HIGH),
            "invalid incumbent")
    scale=FRACTIONS[round_index]*(HIGH-LOW)
    offsets=[]
    for i in range(6):
        for sign in (-1,1):
            d=np.zeros(6);d[i]=sign*scale[i];offsets.append(d)
    a,b=PAIR_DIMS[round_index%len(PAIR_DIMS)]
    for i in (-1,1):
        for j in (-1,1):
            d=np.zeros(6);d[a]=i*scale[a];d[b]=j*scale[b];offsets.append(d)
    proposals=np.clip(p+np.stack(offsets),LOW+1e-8,HIGH-1e-8)
    require(proposals.shape==(16,6),"unexpected pattern budget")
    return proposals


def fit_pattern(evaluate):
    """Identical original global seed/bank; same total 386 eval count."""
    rng=np.random.default_rng(20261223)
    bank=np.vstack([DEFAULT,rng.uniform(LOW,HIGH,(256,6))])
    evaluated=0
    def call(p):
        nonlocal evaluated
        loss=np.asarray(evaluate(p),dtype=float)
        require(loss.shape==(len(p),) and np.isfinite(loss).all() and np.all(loss>=0),
                "invalid training objective")
        evaluated+=len(p)
        return loss
    losses=call(bank)
    index=int(np.argmin(losses))
    best=bank[index].copy()
    chosen=float(losses[index])
    initial_loss=chosen
    rounds=[]
    for i in range(len(FRACTIONS)):
        proposals=pattern_proposals(best,i)
        score=call(proposals)
        j=int(np.argmin(score))
        moved=score[j]<chosen
        if moved:
            best=proposals[j].copy()
            chosen=float(score[j])
        rounds.append({"round":i,"loss":chosen,"moved":bool(moved)})
    final=float(call(best[None,:])[0])
    require(evaluated==386 and abs(final-chosen)<=1e-12,"candidate count or objective repeat mismatch")
    return best,final,{"candidate_evaluations":evaluated,"global_loss":initial_loss,"rounds":rounds}


def summary(records):
    spike=[x for x in records if x["metrics"]["actual_spike_count"]>0]
    silent=[x for x in records if x["metrics"]["actual_spike_count"]==0]
    n=len(spike)
    return {"all":len(records),"spiking":n,"silent":len(silent),
            "strict_pass":sum(x["criteria"]["pass"] for x in records),
            "strict_spiking_pass":sum(x["criteria"]["pass"] for x in spike),
            "strict_silent_pass":sum(x["criteria"]["pass"] for x in silent),
            "spiking_mean_f1":float(np.mean([x["metrics"]["event_f1_5ms"] for x in spike])) if n else None,
            "missed_firing":sum(x["metrics"]["predicted_spike_count"]==0 for x in spike),
            "false_firing":sum(x["metrics"]["predicted_spike_count"]>0 for x in silent),
            "count_gate_pass":sum(x["criteria"]["count_ok"] for x in records),
            "voltage_gate_pass":sum(x["criteria"]["voltage_ok"] for x in records)}


def qualifies(control,candidate):
    require(control["all"]==candidate["all"] and control["spiking"]==candidate["spiking"],
            "comparison inventories differ")
    return bool(control["spiking"]>0 and candidate["strict_spiking_pass"]>control["strict_spiking_pass"]
                and candidate["spiking_mean_f1"]>control["spiking_mean_f1"]
                and candidate["missed_firing"]<=control["missed_firing"]
                and candidate["false_firing"]<=control["false_firing"]
                and candidate["count_gate_pass"]>=control["count_gate_pass"]
                and candidate["voltage_gate_pass"]>=control["voltage_gate_pass"])


def assess_phase(ref,gate,frozen,levels):
    """Generate once after preceding qualification; no fit API in this loop."""
    results=[]
    for case in frozen:
        truth=np.array(case["truth"])
        rows=synthetic_rows(ref,truth,levels)
        control=score_rows(ref,gate,np.array(case["control_parameters"]),rows)
        candidate=score_rows(ref,gate,np.array(case["candidate_parameters"]),rows)
        results.append({"case":case["case"],"control":control,"candidate":candidate})
    a=summary([x for r in results for x in r["control"]])
    b=summary([x for r in results for x in r["candidate"]])
    return {"levels_pA":list(levels),"control_summary":a,"candidate_summary":b,
            "qualified":qualifies(a,b),"cases":results}


def run_search(texts):
    ref,opt,gate=load_reference(texts)
    frozen=[]
    train_keys=tuple(k*1000 for k in TRAIN)
    for case,truth in enumerate(TRUTHS,1):
        rows=synthetic_rows(ref,truth,TRAIN)
        lattice=np.arange(0,N,10)*DT
        if any(opt["training_voltage_mask"](r,lattice).mean()<.5 for r in rows):
            frozen.append({"case":case,"truth":truth.tolist(),"status":"training_mask_insufficient"})
            continue
        def eval_loss(p):
            return opt["voltage_training_loss"](p,rows,train_levels=train_keys,passive=PASSIVE)
        oracle=float(eval_loss(truth[None,:])[0])  # diagnostics only
        control,cl,dl=opt["fit_voltage"](rows,train_levels=train_keys,passive=PASSIVE)
        candidate,pl,diag=fit_pattern(eval_loss)
        c_metrics=score_rows(ref,gate,control,rows)
        p_metrics=score_rows(ref,gate,candidate,rows)
        frozen.append({"case":case,"truth":truth.tolist(),"status":"compared",
                       "oracle_loss":oracle,"default_loss":dl,"control_loss":cl,"candidate_loss":pl,
                       "control_candidate_evaluations":386,"candidate_evaluations":diag["candidate_evaluations"],
                       "control_parameters":control.tolist(),"candidate_parameters":candidate.tolist(),
                       "candidate_global_loss":diag["global_loss"],"rounds":diag["rounds"],
                       "control_training_gate":summary(c_metrics),"candidate_training_gate":summary(p_metrics)})
    compared=[c for c in frozen if c["status"]=="compared"]
    strict=sum(c["control_loss"]>0 and c["candidate_loss"]<c["control_loss"]-1e-12 for c in compared)
    noninferior=all(c["candidate_loss"]<=c["control_loss"]+1e-12 for c in compared)
    qualifies_training=len(compared)==len(TRUTHS) and strict>=4 and noninferior
    result={"status":"synthetic_only","human_waveform_count":0,"model_promotion":False,
            "train_levels_pA":list(TRAIN),"validation_levels_planned_pA":list(VALIDATION),
            "test_levels_planned_pA":list(TEST),"training_cases":frozen,
            "training_gate":{"strict_wins":strict,"all_compared":len(compared)==len(TRUTHS),
                             "no_loss_regressions":noninferior,"qualified":qualifies_training},
            "validation":{"status":"not_generated"},"test":{"status":"not_generated"}}
    if qualifies_training:
        result["validation"]=assess_phase(ref,gate,compared,VALIDATION)
        if result["validation"]["qualified"]:
            result["test"]=assess_phase(ref,gate,compared,TEST)
    return result


class Synthetic(unittest.TestCase):
    def test_pattern_shape_bounds(self):
        for i in range(8):
            x=pattern_proposals(DEFAULT,i)
            self.assertEqual(x.shape,(16,6))
            self.assertTrue(np.all(LOW<x) and np.all(x<HIGH))
        self.assertTrue(np.array_equal(pattern_proposals(DEFAULT,0),pattern_proposals(DEFAULT,0)))

    def test_budget_and_monotone_objective(self):
        counts=[]
        def objective(p):
            counts.append(len(p))
            return np.sum(((p-TRUTHS[0])/(HIGH-LOW))**2,axis=1)
        p,l,d=fit_pattern(objective)
        self.assertEqual(counts,[257]+[16]*8+[1])
        self.assertEqual(d["candidate_evaluations"],386)
        a=[d["global_loss"]]+[r["loss"] for r in d["rounds"]]
        self.assertTrue(all(x>=y for x,y in zip(a,a[1:])))
        self.assertEqual(l,a[-1])

    def test_partition_no_prior_truth(self):
        self.assertEqual(set(TRAIN)|set(VALIDATION)|set(TEST),set(LEVELS))
        self.assertEqual(len(TRAIN)+len(VALIDATION)+len(TEST),len(LEVELS))
        self.assertTrue(all(not np.array_equal(t,DEFAULT) and not np.array_equal(t,OFFGRID)
                            for t in TRUTHS))

    def test_qualification_does_not_reward_silence(self):
        a=dict(all=4,spiking=2,strict_spiking_pass=1,spiking_mean_f1=.6,missed_firing=0,
               false_firing=0,count_gate_pass=4,voltage_gate_pass=4)
        b=dict(a,strict_spiking_pass=2,spiking_mean_f1=.8)
        self.assertTrue(qualifies(a,b))
        self.assertFalse(qualifies(a,dict(b,missed_firing=1)))
        self.assertFalse(qualifies(a,dict(b,count_gate_pass=3)))
        self.assertFalse(qualifies(a,dict(b,strict_spiking_pass=1)))


if __name__=="__main__":
    import sys
    if sys.argv[1:]==["--self-test"]:
        unittest.main(argv=[sys.argv[0]])
    elif len(sys.argv)==3 and sys.argv[1]=="--reference-root":
        root=Path(sys.argv[2])/"data/empirical/human_patchseq"
        print(json.dumps(run_search({k:(root/k).read_text(encoding="utf-8") for k in PINS}),
                         indent=2,allow_nan=False))
    else:
        raise SystemExit("use --self-test or --reference-root PATH")
