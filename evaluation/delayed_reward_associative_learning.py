"""Controlled delayed-reward cue association in a synthetic AdEx circuit.

Both cues receive identical teacher stimulation and equal training exposure.
Only signed reward predicts which cue should later elicit a response.
"""
from __future__ import annotations

import argparse
from dataclasses import replace
import json
from pathlib import Path

import torch

from core.eligibility_traces import ThreeFactorSTDPParameters
from core.heterogeneous_adex_circuit import simulate_heterogeneous_circuit
from evaluation.arrival_stdp_associative_learning import _circuit, _evaluate, _test_drive
from evaluation.matched_neural_step_benchmark import _metadata

BLOCK_STEPS = 200
TEACHER_TICKS = (7, 15, 23)
CUE_TICKS = (4, 12, 20)
REWARD_TICKS = (31, 63, 143)
# 4, 20, 60 ms after the final teacher stimulus.
PARAMETERS = ThreeFactorSTDPParameters(tau_plus_ms=8., tau_minus_ms=8.,
                                     tau_eligibility_ms=8., a_plus=.7, a_minus=.12,
                                     learning_rate=1., weight_max=8.)
CONDITIONS = ("zero_reward", "delay_4ms", "delay_20ms", "delay_60ms", "reversed_4ms")
TRAIN_PAIRS = 4
TEST_PAIRS = 16
TEST_SEED = 20261224
MIN_ACCURACY = .75
MIN_GAIN = .25


def training_protocol(pairs: int):
    """Same current and teacher pulses for each condition in a matched batch."""
    rows = len(CONDITIONS)
    drive = torch.zeros(2 * pairs * BLOCK_STEPS, rows, 3, dtype=torch.float64)
    reward = torch.zeros(drive.shape[:2], dtype=drive.dtype)
    episodes = []
    for pair in range(pairs):
        # Counterbalance cue order across pairs.
        for offset, cue in enumerate((0, 1) if pair % 2 == 0 else (1, 0)):
            start = (2 * pair + offset) * BLOCK_STEPS
            drive[[start + t for t in CUE_TICKS], :, cue] = 100_000.
            drive[[start + t for t in TEACHER_TICKS], :, 2] = 100_000.
            sign = 1. if cue == 0 else -1.
            for column, tick in enumerate(REWARD_TICKS, start=1):
                reward[start + tick, column] = sign
            reward[start + REWARD_TICKS[0], 4] = -sign
            episodes.append({"start_step": start, "cue": cue})
    return drive, reward, episodes


def run(*, quick: bool = False):
    base = _circuit()
    pairs = 1 if quick else TRAIN_PAIRS
    test_pairs = 4 if quick else TEST_PAIRS
    drive, reward, episodes = training_protocol(pairs)
    learned = replace(base, plasticity_parameters=PARAMETERS)
    train = simulate_heterogeneous_circuit(learned, drive, modulator=reward)
    weights = train.final_state.plasticity.weights_nS
    # Fresh reset circuit; test has neither reward nor external response drive.
    tests, labels, patterns = _test_drive(test_pairs, TEST_SEED)
    results = {}
    for i, name in enumerate(CONDITIONS):
        outcome = _evaluate(base, weights[i].clone(), tests, labels)
        outcome["training_spike_counts"] = train.spikes[:, i].sum(dim=0).tolist()
        outcome["weight_preference_nS"] = float(weights[i, 0] - weights[i, 1])
        outcome["reward_count"] = int(torch.count_nonzero(reward[:, i]))
        results[name] = outcome
    near, far, mid = (results[x] for x in ("delay_4ms", "delay_60ms", "delay_20ms"))
    fixed, reverse = results["zero_reward"], results["reversed_4ms"]
    gain = near["accuracy"] - fixed["accuracy"]
    # Task acceptance and mechanism acceptance are deliberately distinct.
    reversed_prefers_b = reverse["negative_response_rate"] > reverse["positive_response_rate"]
    delay_order = near["weight_preference_nS"] > mid["weight_preference_nS"] > far["weight_preference_nS"] >= 0.
    long_delay_control = far["accuracy"] <= fixed["accuracy"] and far["weight_preference_nS"] < .1
    accepted = (near["accuracy"] >= MIN_ACCURACY and gain >= MIN_GAIN and reversed_prefers_b
                and delay_order and long_delay_control)
    return {
        "experiment_kind": "synthetic-delayed-reward-cue-association-v1",
        "environment": _metadata(torch.device("cpu")),
        "protocol": {
            "quick": quick, "training_pairs": pairs, "block_steps": BLOCK_STEPS,
            "episodes": episodes, "cue_ticks": CUE_TICKS, "teacher_ticks": TEACHER_TICKS,
            "reward_ticks": REWARD_TICKS, "delay_ms_from_final_teacher_stimulus": [4.,20.,60.],
            "test_seed": TEST_SEED, "test_pairs": test_pairs, "heldout_patterns": patterns,
            "dt_ms": base.dt_ms, "parameters": vars(PARAMETERS),
            "test_teacher": False, "test_reward": False, "test_plasticity": False,
            "minimum_accuracy": MIN_ACCURACY, "minimum_gain_vs_zero_reward": MIN_GAIN,
            "requires_reversal_and_monotonic_weight_preference": True,
            "maximum_long_delay_weight_preference_nS": .1,
        },
        "results": results, "accuracy_gain_vs_zero_reward": gain,
        "reversed_control_prefers_b": reversed_prefers_b,
        "delay_order": delay_order, "long_delay_control": long_delay_control,
        "acceptance": "not_evaluated_quick" if quick else "passed" if accepted else "failed",
        "limitations": [
            "Three engineered neurons; both cues have explicit teacher spikes during training.",
            "Reward labels supplied externally; no reward inference, policy search, or gradient baseline.",
            "Delay measured from final teacher stimulus, not a fitted biological reward delay.",
            "Frozen learned weights transferred to reset state; not a retention-duration experiment.",
            "Single deterministic training sequence and held-out synthetic pulse schedules only.",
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
