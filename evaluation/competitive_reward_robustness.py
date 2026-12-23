"""Counterbalanced sensitivity study plus four-parameter gradient control.

The gradient control uses the same composite feature identities, rewards as
binary targets, initial weight count and episode order, but is a static
classifier without spiking dynamics or teacher currents. It is not a
compute-matched comparison between neural simulators.
"""
from __future__ import annotations

import argparse
from dataclasses import replace
import json
from pathlib import Path

import torch

from core.heterogeneous_adex_circuit import simulate_heterogeneous_circuit
from evaluation.arrival_stdp_associative_learning import _test_drive
from evaluation.delayed_reward_associative_learning import (
    BLOCK_STEPS, CUE_TICKS, TEACHER_TICKS, REWARD_TICKS, PARAMETERS,
)
from evaluation.matched_neural_step_benchmark import _metadata
from evaluation.overlapping_reward_rehearsal import PATTERNS, _test
from evaluation.sequential_reward_retention import circuit, GAP_STEPS

ORDERS = ((0,0,1,1), (0,1,0,1), (1,0,1,0), (1,1,0,0))
CAPS = (None, 4., 6., 8.)
TEST_SEEDS = (20261227, 20261228)
TEST_PAIRS = 8
GRADIENT_THRESHOLD = 3.25  # midpoint of 1 nS untrained and 5.5 nS prior witness
GRADIENT_RATE = 1.


def episodes(order, *, start_positive):
    """Each pair has one positive and negative episode; alternate pair order."""
    return [(task, label) for i, task in enumerate(order)
            for label in ((0,1) if (i % 2 == 0) == start_positive else (1,0))]


def _stimuli(schedules):
    rows = len(schedules)
    current = torch.zeros(len(schedules[0]) * BLOCK_STEPS, rows, 5, dtype=torch.float64)
    reward = torch.zeros(current.shape[:2], dtype=current.dtype)
    for col, schedule in enumerate(schedules):
        for i, (task, label) in enumerate(schedule):
            start = i * BLOCK_STEPS
            for cue in PATTERNS[task][label]:
                current[[start + t for t in CUE_TICKS], col, cue] = 100_000.
            current[[start + t for t in TEACHER_TICKS], col, 4] = 100_000.
            reward[start + REWARD_TICKS[0], col] = 1. if label == 0 else -1.
    return current,reward


def _gradient_train(schedule, cap):
    weights = torch.full((4,), .5, dtype=torch.float64, requires_grad=True)
    for task, label in schedule:
        x = torch.zeros_like(weights)
        x[list(PATTERNS[task][label])] = 1.
        target = weights.new_tensor(1. if label == 0 else 0.)
        loss = torch.nn.functional.binary_cross_entropy_with_logits(x.dot(weights) - GRADIENT_THRESHOLD, target)
        gradient, = torch.autograd.grad(loss, weights)
        with torch.no_grad():
            weights.sub_(GRADIENT_RATE * gradient).clamp_(0., PARAMETERS.weight_max)
            if cap is not None and weights.sum() > cap:
                weights.mul_(cap / weights.sum())
    return weights.detach().clone()


def _gradient_accuracy(weights, template, labels, task):
    features = weights.new_zeros((labels.numel(),4))
    for label, pattern in enumerate(PATTERNS[task]):
        # Exactly the same held-out cue occurrences, but no temporal encoding.
        present = template[:,:,label].any(dim=0)
        for cue in pattern:
            features[present,cue] = 1.
    predicted = features @ weights >= GRADIENT_THRESHOLD
    return float((predicted == labels).double().mean())


def _summary(cases):
    values = [x["mean_accuracy"] for x in cases]
    return {"mean": sum(values)/len(values), "min": min(values), "max": max(values),
            "joint_perfect_cases": sum(x == 1. for x in values), "cases": len(values)}


def run(*, quick=False):
    orders = ORDERS[:2] if quick else ORDERS
    caps = (None,6.) if quick else CAPS
    seeds = TEST_SEEDS[:1] if quick else TEST_SEEDS
    base = circuit()
    first = [episodes((0,)*4,start_positive=i%2==0) for i,_ in enumerate(orders)]
    second = [episodes(order,start_positive=i%2==0) for i,order in enumerate(orders)]
    a,r1 = _stimuli(first)
    b,r2 = _stimuli(second)
    gap = a.new_zeros((GAP_STEPS,len(orders),5))
    heldout = [_test_drive(TEST_PAIRS,seed)[:2] for seed in seeds]
    reports = {}
    for cap in caps:
        config = replace(base,plasticity_parameters=PARAMETERS,excitatory_budget_nS=cap)
        s1 = simulate_heterogeneous_circuit(config,a,modulator=r1).final_state
        sg = simulate_heterogeneous_circuit(config,gap,modulator=gap[...,0],initial_state=s1).final_state
        s2 = simulate_heterogeneous_circuit(config,b,modulator=r2,initial_state=sg).final_state
        local, gradient = [], []
        for i,order in enumerate(orders):
            w = s2.plasticity.weights_nS[i]
            gw = _gradient_train(first[i]+second[i],cap)
            for seed,(test,labels) in zip(seeds,heldout):
                old,new = [_test(base,w,test,labels,t)["accuracy"] for t in (0,1)]
                old1 = _test(base,s1.plasticity.weights_nS[i],test,labels,0)["accuracy"]
                local.append({"order": order,"seed":seed,"old":old,"new":new,
                              "first_old":old1,"backward_transfer":old-old1,
                              "mean_accuracy":(old+new)/2,"weights_nS":w.tolist()})
                go,gn = [_gradient_accuracy(gw,test,labels,t) for t in (0,1)]
                gradient.append({"order":order,"seed":seed,"old":go,"new":gn,
                                 "mean_accuracy":(go+gn)/2,"weights":gw.tolist()})
        reports["uncapped" if cap is None else str(cap)] = {
            "cap_nS":cap,"gap_weights_exact":torch.equal(s1.plasticity.weights_nS,sg.plasticity.weights_nS),
            "local":local,"gradient":gradient,
            "local_summary":_summary(local),"gradient_summary":_summary(gradient),
        }
    return {
        "experiment_kind":"synthetic-competitive-reward-robustness-v1",
        "environment":_metadata(torch.device("cpu")),
        "protocol":{"quick":quick,"orders":orders,"caps":caps,"heldout_seeds":seeds,
                    "pairs_per_seed":TEST_PAIRS,"first_episodes":8,"second_episodes":8,
                    "trainable_weights_per_method":4,"gradient_fixed_threshold":GRADIENT_THRESHOLD,
                    "gradient_rate":GRADIENT_RATE,"gradient_target":"sign of explicit reward",
                    "selection":"report every cap/order/seed; no held-out selection"},
        "results":reports,
        "limitations":[
            "Four deterministic orders with balanced label order and two held-out jitter/amplitude seeds; not independent biological data.",
            "Gradient BCE uses static binary features, one update per reward event and fixed threshold; no spikes, teacher current or timing.",
            "Weights constrained in both methods, but no equal compute budget or hardware efficiency comparison.",
            "No parameter chosen from held-out results; the 6 nS setting is carried from previous protocol."
        ],
    }


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--quick",action="store_true")
    parser.add_argument("--output",type=Path,required=True)
    args=parser.parse_args()
    torch.set_num_threads(2)
    report=json.dumps(run(quick=args.quick),indent=2,allow_nan=False)
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(report+"\n",encoding="utf-8")
    print(report)


if __name__=="__main__":
    main()
