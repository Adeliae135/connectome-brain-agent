"""Synthetic sequential reward learning: retention, disjoint transfer and conflict."""
from __future__ import annotations

import argparse
from dataclasses import replace
import json
from pathlib import Path

import torch

from core.adaptive_dynamics import AdExParameters
from core.heterogeneous_adex import HeterogeneousAdExConfiguration
from core.heterogeneous_adex_circuit import HeterogeneousCircuitConfiguration, simulate_heterogeneous_circuit
from core.sparse_connectivity import SparseConnectivity
from evaluation.arrival_stdp_associative_learning import _test_drive
from evaluation.delayed_reward_associative_learning import PARAMETERS, training_protocol
from evaluation.matched_neural_step_benchmark import _metadata

CONDITIONS = ("quiet", "zero_reward_exposure", "disjoint", "conflict")
GAP_STEPS = 400
TRAIN_PAIRS = 4
TEST_PAIRS = 16
TEST_SEED = 20261225
MIN_ACCURACY = .75
MIN_CONFLICT_DROP = .25


def circuit():
    neurons = HeterogeneousAdExConfiguration(
        ("a", "b", "c", "d", "response"), (AdExParameters(),) * 5)
    graph = SparseConnectivity(torch.arange(4), torch.full((4,), 4, dtype=torch.int64),
                               torch.full((4,), .5, dtype=torch.float64),
                               torch.zeros(4, dtype=torch.bool), 5, 5)
    return HeterogeneousCircuitConfiguration(neurons, graph, (2,) * 4, .5, substeps=2)


def _place(template, cue_pair):
    drive = template.new_zeros((*template.shape[:-1], 5))
    drive[..., cue_pair[0]] = template[..., 0]
    drive[..., cue_pair[1]] = template[..., 1]
    drive[..., 4] = template[..., 2]
    return drive


def stages(pairs):
    template, reward, _ = training_protocol(pairs)
    # Each condition has the identical first-task training history.
    old = _place(template[:, 1:2], (0, 1))
    first = old.expand(-1, len(CONDITIONS), -1).clone()
    first_reward = reward[:, 1:2].expand(-1, len(CONDITIONS)).clone()
    second = torch.zeros_like(first)
    second_reward = torch.zeros_like(first_reward)
    second[:, 1:2] = old
    second[:, 2:3] = _place(template[:, 1:2], (2, 3))
    second[:, 3:4] = old
    second_reward[:, 2] = reward[:, 1]
    second_reward[:, 3] = -reward[:, 1]
    return first, first_reward, second, second_reward


def _evaluate(base, weights, template, labels, cue_pair):
    frozen = replace(base, connectivity=replace(base.connectivity, weights_nS=weights.clone()))
    trace = simulate_heterogeneous_circuit(frozen, _place(template, cue_pair))
    response = trace.spikes[5:70, :, 4].any(dim=0)
    return {
        "accuracy": float((response == labels).double().mean()),
        "positive_response_rate": float(response[labels].double().mean()),
        "negative_response_rate": float(response[~labels].double().mean()),
    }


def run(*, quick=False):
    base = circuit()
    learned = replace(base, plasticity_parameters=PARAMETERS)
    pairs = 1 if quick else TRAIN_PAIRS
    first, r1, second, r2 = stages(pairs)
    s1 = simulate_heterogeneous_circuit(learned, first, modulator=r1).final_state
    gap = first.new_zeros((GAP_STEPS, len(CONDITIONS), 5))
    sg = simulate_heterogeneous_circuit(learned, gap, modulator=gap[..., 0], initial_state=s1).final_state
    s2 = simulate_heterogeneous_circuit(learned, second, modulator=r2, initial_state=sg).final_state
    before, after_gap, after = (s.plasticity.weights_nS for s in (s1, sg, s2))
    test, labels, patterns = _test_drive(4 if quick else TEST_PAIRS, TEST_SEED)
    first_old = _evaluate(base, before[0], test, labels, (0,1))
    first_new = _evaluate(base, before[0], test, labels, (2,3))
    gap_old = _evaluate(base, after_gap[0], test, labels, (0,1))
    results = {}
    for i, condition in enumerate(CONDITIONS):
        old = _evaluate(base, after[i], test, labels, (0,1))
        new = _evaluate(base, after[i], test, labels, (2,3))
        # Conflict trains the opposite association on the same cues. The
        # compatible disjoint task uses distinct input edges to the same post.
        results[condition] = {
            "old_task": old, "disjoint_task": new,
            "reversed_old_task_accuracy": 1. - old["accuracy"],
            "old_backward_transfer": old["accuracy"] - first_old["accuracy"],
            "disjoint_task_gain": new["accuracy"] - first_new["accuracy"],
            "final_weights_nS": after[i].tolist(),
            "old_edge_max_abs_change_nS": float((after[i,:2] - before[i,:2]).abs().max()),
            "weights_at_lower_bound": int((after[i] == PARAMETERS.weight_min).sum()),
            "weights_at_upper_bound": int((after[i] == PARAMETERS.weight_max).sum()),
        }
    gap_exact = torch.equal(before, after_gap)
    zero_exact = torch.equal(before[:2], after[:2])
    disjoint = results["disjoint"]
    conflict = results["conflict"]
    passed = (
        first_old["accuracy"] >= MIN_ACCURACY and gap_exact and gap_old == first_old
        and zero_exact and all(results[c]["old_task"] == first_old for c in CONDITIONS[:2])
        and disjoint["old_task"]["accuracy"] >= MIN_ACCURACY
        and disjoint["disjoint_task"]["accuracy"] >= MIN_ACCURACY
        and conflict["reversed_old_task_accuracy"] >= MIN_ACCURACY
        and conflict["old_backward_transfer"] <= -MIN_CONFLICT_DROP
    )
    return {
        "experiment_kind": "synthetic-sequential-reward-retention-v1",
        "environment": _metadata(torch.device("cpu")),
        "protocol": {
            "quick": quick, "train_pairs_per_stage": pairs, "quiet_gap_steps": GAP_STEPS,
            "dt_ms": base.dt_ms, "quiet_gap_ms": GAP_STEPS * base.dt_ms,
            "stage2_steps": second.shape[0], "test_seed": TEST_SEED,
            "heldout_patterns": patterns, "test_teacher": False, "test_reward": False,
            "minimum_accuracy": MIN_ACCURACY, "minimum_conflict_drop": MIN_CONFLICT_DROP,
            "parameters": vars(PARAMETERS),
        },
        "initial_trained_weights_nS": before[0].tolist(),
        "first_task_before_stage2": first_old, "new_task_before_stage2": first_new,
        "old_task_after_quiet_gap": gap_old, "quiet_gap_weights_exact": gap_exact,
        "zero_reward_weights_exact": zero_exact,
        "results": results, "acceptance": "not_evaluated_quick" if quick else "passed" if passed else "failed",
        "limitations": [
            "Five synthetic neurons and four input edges sharing one response cell.",
            "Disjoint tasks do not share trainable edges; this is not capacity scaling.",
            "Conflicting labels on identical cues are unresolvable without context; reversal is not evidence of generalized catastrophic forgetting.",
            "Quiet duration is simulated milliseconds; fixed weights do not model biological decay or long-term consolidation.",
            "No reward inference, replay, homeostasis, matched gradient baseline or empirical promotion.",
        ],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(2)
    report = json.dumps(run(quick=args.quick), indent=2, allow_nan=False)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(report + "\n", encoding="utf-8")
    print(report)


if __name__ == "__main__":
    main()
