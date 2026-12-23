"""Compatible shared-edge sequential learning and budget-matched rehearsal."""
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
from evaluation.sequential_reward_retention import circuit, GAP_STEPS

# Positive and negative composite cue patterns, no conflicting labels.
PATTERNS = (((0, 1), (2, 3)), ((0, 2), (1, 3)))
CONDITIONS = ("zero_reward", "new_only", "mixed_rehearsal")
TRAIN_PAIRS = 4
TEST_PAIRS = 16
TEST_SEED = 20261226


def _phase(task_ids):
    pairs = len(task_ids)
    columns = len(task_ids[0])
    current = torch.zeros(2 * pairs * BLOCK_STEPS, columns, 5, dtype=torch.float64)
    reward = torch.zeros(current.shape[:2], dtype=current.dtype)
    for pair, tasks in enumerate(task_ids):
        for slot, label in enumerate((0, 1) if pair % 2 == 0 else (1, 0)):
            start = (pair * 2 + slot) * BLOCK_STEPS
            for col, task in enumerate(tasks):
                for cue in PATTERNS[task][label]:
                    current[[start + t for t in CUE_TICKS], col, cue] = 100_000.
                current[[start + t for t in TEACHER_TICKS], col, 4] = 100_000.
                reward[start + REWARD_TICKS[0], col] = 1. if label == 0 else -1.
    return current, reward


def phases(pairs):
    first, r1 = _phase([(0, 0, 0)] * pairs)
    second, r2 = _phase([(1, 1, i % 2) for i in range(pairs)])
    r2[:, 0].zero_()
    return first, r1, second, r2


def _test(base, weights, template, labels, task):
    drive = template.new_zeros((*template.shape[:-1], 5))
    for label, pattern in enumerate(PATTERNS[task]):
        for cue in pattern:
            drive[:, :, cue] += template[:, :, label]
    frozen = replace(base, connectivity=replace(base.connectivity, weights_nS=weights.clone()))
    trace = simulate_heterogeneous_circuit(frozen, drive)
    response = trace.spikes[5:70, :, 4].any(dim=0)
    return {
        "accuracy": float((response == labels).double().mean()),
        "positive_response_rate": float(response[labels].double().mean()),
        "negative_response_rate": float(response[~labels].double().mean()),
    }


def run(*, quick=False, excitatory_budget_nS=None):
    base = circuit()
    learned = replace(base, plasticity_parameters=PARAMETERS, excitatory_budget_nS=excitatory_budget_nS)
    pairs = 2 if quick else TRAIN_PAIRS
    a, r1, b, r2 = phases(pairs)
    s1 = simulate_heterogeneous_circuit(learned, a, modulator=r1).final_state
    gap = a.new_zeros((GAP_STEPS, len(CONDITIONS), 5))
    sg = simulate_heterogeneous_circuit(learned, gap, modulator=gap[..., 0], initial_state=s1).final_state
    s2 = simulate_heterogeneous_circuit(learned, b, modulator=r2, initial_state=sg).final_state
    w1, wg, w2 = (s.plasticity.weights_nS for s in (s1, sg, s2))
    test, labels, patterns = _test_drive(4 if quick else TEST_PAIRS, TEST_SEED)
    initial = [_test(base, base.connectivity.weights_nS, test, labels, task) for task in (0,1)]
    before = [_test(base, w1[0], test, labels, task) for task in (0,1)]
    # Analytic feasible witness: A is positive in both tasks, D is negative
    # in both; one strong A edge is sufficient, without any task ID.
    witness = [_test(base, w1.new_tensor([5.5,0.,0.,0.]), test, labels, task) for task in (0,1)]
    results = {}
    for i, condition in enumerate(CONDITIONS):
        metrics = [_test(base, w2[i], test, labels, task) for task in (0,1)]
        results[condition] = {
            "tasks": metrics,
            "old_backward_transfer": metrics[0]["accuracy"] - before[0]["accuracy"],
            "new_gain_vs_before": metrics[1]["accuracy"] - before[1]["accuracy"],
            "mean_accuracy": sum(m["accuracy"] for m in metrics) / 2,
            "weights_nS": w2[i].tolist(),
            "mean_abs_weight_change_nS": float((w2[i] - w1[i]).abs().mean()),
            "near_lower_bound_count": int((w2[i] <= PARAMETERS.weight_min + 1e-3).sum()),
            "near_upper_bound_count": int((w2[i] >= PARAMETERS.weight_max - 1e-3).sum()),
            "stage2_old_pairs": pairs // 2 if i == 2 else 0,
            "stage2_new_pairs": pairs // 2 if i == 2 else pairs,
            "stage2_reward_events": int(r2[:, i].count_nonzero()),
        }
    exact_gap = torch.equal(w1,wg)
    exact_zero = torch.equal(w1[0],w2[0])
    # A protocol test does NOT declare rehearsal effective merely because
    # its measurement completed. Report observed differences separately.
    controls = (exact_gap and exact_zero and before[0]["accuracy"] >= .75
                and all(m["accuracy"] >= .75 for m in witness))
    new = results["new_only"]
    mixed = results["mixed_rehearsal"]
    return {
        "experiment_kind": "synthetic-compatible-overlap-rehearsal-v1",
        "environment": _metadata(torch.device("cpu")),
        "protocol": {
            "quick": quick, "feature_patterns": PATTERNS, "training_pairs_per_stage": pairs,
            "stage2_steps": b.shape[0], "gap_ms": GAP_STEPS * base.dt_ms,
            "heldout_seed": TEST_SEED, "heldout_patterns": patterns,
            "parameters": vars(PARAMETERS), "excitatory_budget_nS": excitatory_budget_nS,
            "test_teacher": False, "test_reward": False,
            "mixed_budget": "same total pairs and reward events, half new task exposure",
        },
        "untrained": initial, "before_stage2": before, "initial_trained_weights_nS": w1[0].tolist(),
        "feasible_witness": witness, "gap_weights_exact": exact_gap,
        "zero_reward_weights_exact": exact_zero, "results": results,
        "mixed_minus_new_only_old_accuracy": mixed["tasks"][0]["accuracy"] - new["tasks"][0]["accuracy"],
        "mixed_minus_new_only_new_accuracy": mixed["tasks"][1]["accuracy"] - new["tasks"][1]["accuracy"],
        "mixed_minus_new_only_mean_accuracy": mixed["mean_accuracy"] - new["mean_accuracy"],
        "protocol_acceptance": "not_evaluated_quick" if quick else "passed" if controls else "failed",
        "limitations": [
            "All four edges shared; labels compatible by a common feature, but engineered five-neuron task only.",
            "Rehearsal is externally scheduled stimulus repetition, not autonomous sleep or memory replay.",
            "Mixed training uses the same total pair and reward budget but half as many second-task examples.",
            "No learned feature encoder, empirical parameter fitting, multiple random training seeds or gradient baseline.",
        ],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--excitatory-budget-ns", type=float)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(2)
    report = json.dumps(run(quick=args.quick, excitatory_budget_nS=args.excitatory_budget_ns), indent=2, allow_nan=False)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(report + "\n", encoding="utf-8")
    print(report)


if __name__ == "__main__":
    main()
