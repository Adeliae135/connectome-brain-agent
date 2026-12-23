"""Controlled information transfer in the actual synthetic AdEx circuit.

This experiment estimates a decoder-based lower bound on stimulus information,
not the total entropy or linguistic meaning of the neural representation.
Independent input bits select equal-size, disjoint stimulus populations.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import time

import numpy as np
import torch
from scipy.stats import beta

from core.prepared_heterogeneous_circuit import PreparedFixedCircuit
from evaluation.heterogeneous_circuit_benchmark import DT_MS, SEED, workload, _sync
from evaluation.matched_neural_step_benchmark import _metadata

BITS = 32
STEPS = 16
TRAIN = 64
TEST = 128
BATCH = 4
PULSE_PA = 100_000.
NOISE_PA = 100.
VOCAB = 50_000  # illustrative fixed-width symbol conversion, not semantic rate
ALPHA = .05


def binary_entropy(p):
    p=np.asarray(p,dtype=np.float64)
    if not np.isfinite(p).all() or np.any((p<0)|(p>1)):
        raise ValueError("invalid probability")
    with np.errstate(divide="ignore",invalid="ignore"):
        return -(np.where(p>0,p*np.log2(p),0.)+np.where(p<1,(1-p)*np.log2(1-p),0.))


def decoder_fit(features,bits):
    """Linear nearest centroid for each independent bit; train only."""
    x=np.asarray(features,dtype=np.float32)
    y=np.asarray(bits,dtype=np.float32)
    if x.ndim!=2 or y.ndim!=2 or len(x)!=len(y) or not np.isin(y,[0,1]).all():
        raise ValueError("invalid decoder training arrays")
    n1=y.sum(axis=0)
    if np.any((n1==0)|(n1==len(y))):
        raise ValueError("both bit values required in training")
    pos=(y.T@x)/n1[:,None]
    neg=((1-y).T@x)/(len(y)-n1)[:,None]
    weights=pos-neg
    offset=(weights*(pos+neg)).sum(axis=1)/2
    return weights,offset


def decoder_predict(features,model):
    weights,offset=model
    return (np.asarray(features,dtype=np.float32)@weights.T >= offset).astype(np.uint8)


def information_bound(predicted,actual,*,comparisons):
    """Binary Fano lower bounds with simultaneous one-sided binomial intervals.

    For independent uniform inputs, I(X;Y)>=sum_i I(X_i;Y); bit error of
    any fixed decoder bounds its conditional binary entropy. Estimates
    are per held-out trial/step, not additive across time.
    """
    p=np.asarray(predicted);a=np.asarray(actual)
    if p.shape!=a.shape or p.ndim!=2 or len(p)<1 or comparisons<1:
        raise ValueError("invalid heldout arrays")
    successes=(p==a).sum(axis=0)
    accuracy=successes/len(a)
    lower=np.zeros(len(successes),dtype=float)
    positive=successes>0
    lower[positive]=beta.ppf(ALPHA/comparisons,successes[positive],len(a)-successes[positive]+1)
    point=1-binary_entropy(np.maximum(.5,accuracy))
    conservative=1-binary_entropy(np.maximum(.5,lower))
    return {"mean_bit_accuracy":float(accuracy.mean()),
            "point_fano_bits":float(point.sum()),
            "confidence_lower_bits":float(conservative.sum()),
            "per_bit_correct":successes.tolist(),
            "heldout_trials":len(a)}


def stimulus_layout(neurons,bits):
    # First 1/4 of cells split into 2 equally sized groups for every bit;
    # each bit always pulses exactly one group of the same size. The
    # background/noise need not have bit-identical total current. The
    # remaining cells have no label-dependent drive.
    n=neurons//(8*bits)
    if n<1:
        raise ValueError("too few neurons for balanced bit locations")
    return np.arange(2*bits*n).reshape(bits,2,n)


def stimulate(base,labels,layout,seed,device):
    steps,_,neurons=base.shape
    gen=torch.Generator(device="cpu").manual_seed(seed)
    drive=base.cpu().expand(steps,len(labels),neurons).clone()
    drive+=torch.randn(drive.shape,generator=gen)*NOISE_PA
    for j,lab in enumerate(labels):
        indexes=layout[np.arange(len(lab)),lab].reshape(-1)
        # Same stress pulse amplitude as existing learning benchmark;
        # synthetic engineering stimuli, not physiological amplitudes.
        drive[::3,j,indexes]=PULSE_PA
    return drive.to(device)


def evaluate_readout(train,test,train_bits,test_bits):
    """One independent decoder per step plus a cumulative count decoder."""
    steps=train.shape[1]
    bits=train_bits.shape[1]
    # Direct and downstream readouts; all steps and the final prefix.
    comparisons=2*(steps+1)*bits
    rng=np.random.default_rng(SEED+6000)
    shuffle=rng.permutation(len(test_bits))
    reports=[]
    for t in range(steps+1):
        if t==steps:
            x=train.sum(axis=1,dtype=np.uint16)
            y=test.sum(axis=1,dtype=np.uint16)
        else:
            x=train[:,t,:]
            y=test[:,t,:]
        model=decoder_fit(x,train_bits)
        pred=decoder_predict(y,model)
        m=information_bound(pred,test_bits,comparisons=comparisons)
        null=information_bound(pred,test_bits[shuffle],comparisons=comparisons)
        reports.append({"step":t+1 if t<steps else None,"kind":"step" if t<steps else "whole_window_count",
                        **m,"shuffled_label_control":null})
    return reports


def run(device,*,neurons=65536,steps=STEPS,bits=BITS,train_trials=TRAIN,test_trials=TEST,batch=BATCH):
    if not 256<=neurons<=65536 or not 4<=steps<=32 or not 2<=bits<=64 or not 8<=train_trials<=128 or not 8<=test_trials<=256 or not 1<=batch<=8:
        raise ValueError("outside bounded benchmark budgets")
    layout=stimulus_layout(neurons,bits)
    train_rng=np.random.default_rng(SEED+19)
    test_rng=np.random.default_rng(SEED+29)
    train_labels=train_rng.integers(0,2,size=(train_trials,bits),dtype=np.uint8)
    test_labels=test_rng.integers(0,2,size=(test_trials,bits),dtype=np.uint8)
    labels=np.concatenate((train_labels,test_labels))
    cfg,base=workload(neurons,steps,torch.device("cpu"))
    # Same deterministic fixed-weight graph and parameters as scale benchmark.
    if device.type!="cpu":
        from dataclasses import replace
        g=cfg.connectivity
        cfg=replace(cfg,connectivity=replace(g,pre_indices=g.pre_indices.to(device),
                    post_indices=g.post_indices.to(device),weights_nS=g.weights_nS.to(device),
                    is_inhibitory=g.is_inhibitory.to(device)))
    start=time.perf_counter()
    prepared=PreparedFixedCircuit(cfg)
    _sync(device)
    preparation=time.perf_counter()-start
    spikes=np.empty((len(labels),steps,neurons),dtype=bool)
    times=[]
    for i in range(0,len(labels),batch):
        group=labels[i:i+batch]
        drive=stimulate(base,group,layout,SEED+10000+i,device)
        _sync(device)
        t=time.perf_counter()
        trace=prepared.simulate(drive)
        _sync(device)
        times.append(time.perf_counter()-t)
        spikes[i:i+len(group)]=trace.spikes.cpu().numpy().transpose(1,0,2)
        del trace,drive
    train,test=spikes[:train_trials],spikes[train_trials:]
    driven=int(layout.size)
    p=test.mean(axis=0)
    marginal=binary_entropy(p).sum(axis=1)
    direct=evaluate_readout(train[:,:,:driven],test[:,:,:driven],train_labels,test_labels)
    downstream=evaluate_readout(train[:,:,driven:],test[:,:,driven:],train_labels,test_labels)
    return {"kind":"controlled_independent_binary_stimulus_information_v1",
            "environment":_metadata(device),"neurons":neurons,"edges":cfg.connectivity.edge_count,
            "steps":steps,"dt_ms":DT_MS,"seed":SEED,"train_trials":train_trials,"heldout_trials":test_trials,
            "input_bits_per_trial":bits,"train_test_exact_pattern_overlap":len(set(map(bytes,train_labels))&set(map(bytes,test_labels))),
            "direct_input_cells":driven,"unstimulated_readout_cells":neurons-driven,
            "pulse_pA":PULSE_PA,"noise_sd_pA":NOISE_PA,"batch":batch,"preparation_seconds":preparation,
            "simulation_seconds":sum(times),"mean_seconds_per_trial_step":sum(times)/(len(labels)*steps),
            "mean_test_spike_fraction":float(test.mean()),
            "test_spike_fraction_by_step":test.mean(axis=(0,2)).tolist(),
            "unstimulated_spike_fraction_by_step":test[:,:,driven:].mean(axis=(0,2)).tolist(),
            "mean_test_spike_marginal_entropy_bits_per_step":float(marginal.mean()),
            "empirical_marginal_entropy_bits_by_step":marginal.tolist(),
            "illustrative_vocab_size":VOCAB,"max_bits_per_symbol":float(np.log2(VOCAB)),
            "direct_input_readout":direct,"unstimulated_readout":downstream,
            "limitations":["Fixed-weight synthetic circuit with stress pulse and random noise, not a trained cognitive task or physiological protocol.",
                           "Input has at most the chosen number of independent bits per trial. No token semantics or total channel capacity inferred.",
                           "Marginal entropy sum is an empirical upper envelope, not a joint information measurement; correlation and time dependence ignored.",
                           "Per-step decoder information lower bounds cannot be added across steps; whole-window readout is a separate estimate.",
                           "One-sided Bonferroni-adjusted 95% Clopper-Pearson bounds across bits, both readouts and all steps plus whole window."]}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--device",choices=("cpu","mps","cuda"),default="cpu")
    p.add_argument("--neurons",type=int,default=65536)
    p.add_argument("--steps",type=int,default=STEPS)
    p.add_argument("--bits",type=int,default=BITS)
    p.add_argument("--train-trials",type=int,default=TRAIN)
    p.add_argument("--test-trials",type=int,default=TEST)
    p.add_argument("--batch",type=int,default=BATCH)
    p.add_argument("--threads",type=int,default=2)
    p.add_argument("--output",type=Path,required=True)
    a=p.parse_args()
    if not 1<=a.threads<=8:
        p.error("threads outside benchmark budget")
    torch.set_num_threads(a.threads)
    dev=torch.device(a.device)
    if (dev.type=="cuda" and not torch.cuda.is_available()) or (dev.type=="mps" and not torch.backends.mps.is_available()):
        raise RuntimeError("requested hardware unavailable, no silent fallback")
    out=run(dev,neurons=a.neurons,steps=a.steps,bits=a.bits,train_trials=a.train_trials,
            test_trials=a.test_trials,batch=a.batch)
    a.output.parent.mkdir(parents=True,exist_ok=True)
    a.output.write_text(json.dumps(out,indent=2,allow_nan=False)+"\n")
    print(json.dumps({k:v for k,v in out.items() if k not in ("direct_input_readout","unstimulated_readout")},indent=2))
    for key in ("direct_input_readout","unstimulated_readout"):
        print(key,[(r["step"],r["mean_bit_accuracy"],r["point_fano_bits"],r["confidence_lower_bits"]) for r in out[key]])


if __name__=="__main__":
    main()
