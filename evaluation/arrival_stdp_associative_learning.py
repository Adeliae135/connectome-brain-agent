"""Bounded synthetic cue-association experiment for arrival-timed pair-STDP.

Protocol is fixed before evaluating held-out jittered cues. This tests whether
synaptic weights alone retain a teacher-evoked temporal association, not
general intelligence, autonomous task learning, or biological fidelity.
"""
from __future__ import annotations

import argparse
from dataclasses import replace
import json
from pathlib import Path
import random

import torch

from core.adaptive_dynamics import AdExParameters
from core.heterogeneous_adex import HeterogeneousAdExConfiguration
from core.heterogeneous_adex_circuit import HeterogeneousCircuitConfiguration, simulate_heterogeneous_circuit
from core.sparse_connectivity import SparseConnectivity
from core.synaptic_plasticity import PairSTDPParameters
from evaluation.matched_neural_step_benchmark import _metadata

DT_MS = .5
TRAIN_EPOCHS = 4
TEST_PAIRS = 16
TEST_SEED = 20261223
MIN_ACCURACY = .75
MIN_GAIN = .25


def _circuit():
    neurons = HeterogeneousAdExConfiguration(
        ("cue-a", "cue-b", "response"), (AdExParameters(),) * 3,
    )
    graph = SparseConnectivity(torch.tensor([0, 1]), torch.tensor([2, 2]),
                               torch.tensor([.5, .5], dtype=torch.float64),
                               torch.tensor([False, False]), 3, 3)
    return HeterogeneousCircuitConfiguration(neurons, graph, (2, 2), DT_MS, substeps=2)


def _training_drive(epochs: int, paired_cue: int):
    # Both cue neurons receive the same number of pulses; only timing with
    # the teacher differs. The other cue comes later in each training block.
    drive = torch.zeros(320 * epochs, 1, 3, dtype=torch.float64)
    for epoch in range(epochs):
        start = epoch * 320
        for t in (4, 12, 20):
            drive[start + t, 0, paired_cue] = 100_000.
        for t in (7, 15, 23):
            drive[start + t, 0, 2] = 100_000.
        for t in (48, 56, 64):
            drive[start + t, 0, 1 - paired_cue] = 100_000.
    return drive


def _train(base, *, epochs: int, paired_cue: int, enabled: bool):
    params = PairSTDPParameters(tau_plus_ms=8., tau_minus_ms=8.,
                                a_plus=.5 if enabled else 0., a_minus=.12 if enabled else 0.,
                                weight_max=8.)
    config = replace(base, plasticity_parameters=params)
    trace = simulate_heterogeneous_circuit(config, _training_drive(epochs, paired_cue))
    return trace.final_state.plasticity.weights_nS[0].clone(), trace.spikes.sum(dim=(0, 1)).tolist()


def _test_drive(pairs: int, seed: int):
    # Each held-out pulse schedule occurs once with each cue. Jitter,
    # amplitudes, number of pulses and readout window differ from training.
    rng = random.Random(seed)
    drive = torch.zeros(80, 2 * pairs, 3, dtype=torch.float64)
    labels = torch.zeros(2 * pairs, dtype=torch.bool)
    patterns = []
    for i in range(pairs):
        schedule = [t + rng.choice((-1, 0, 1)) for t in (5, 11, 17, 23, 29, 35)]
        amplitude = rng.choice((30_000., 50_000., 70_000.))
        patterns.append({"ticks": schedule, "pA": amplitude})
        for cue in (0, 1):
            trial = i * 2 + cue
            labels[trial] = cue == 0
            for t in schedule:
                drive[t, trial, cue] = amplitude
    return drive, labels, patterns


def _evaluate(base, weights, drive, labels):
    # Explicit frozen transfer of weights into a new test configuration.
    # Initial neuron/trace/queue state is reset, and plasticity is disabled.
    frozen = replace(base, connectivity=replace(base.connectivity, weights_nS=weights.clone()))
    trace = simulate_heterogeneous_circuit(frozen, drive)
    # Fixed decision window, no teacher stimulation or learning on test.
    readout = trace.spikes[5:70, :, 2].any(dim=0)
    tp = int((readout & labels).sum())
    tn = int((~readout & ~labels).sum())
    fp = int((readout & ~labels).sum())
    fn = int((~readout & labels).sum())
    return {
        "weights_nS": weights.tolist(),
        "tp": tp, "tn": tn, "fp": fp, "fn": fn,
        "accuracy": (tp + tn) / labels.numel(),
        "positive_response_rate": tp / int(labels.sum()),
        "negative_response_rate": fp / int((~labels).sum()),
        "readout_spike_counts": trace.spikes[5:70, :, 2].sum(dim=0).tolist(),
    }


def run(*, quick: bool = False):
    epochs = 1 if quick else TRAIN_EPOCHS
    pairs = 4 if quick else TEST_PAIRS
    base = _circuit()
    # Three controls share graph, initial weights, teacher count and test data.
    conditions = {
        "fixed_trained": (0, False),
        "paired_a": (0, True),
        "reversed_b": (1, True),
    }
    trained = {}
    for name, (cue, enabled) in conditions.items():
        weights, spikes = _train(base, epochs=epochs, paired_cue=cue, enabled=enabled)
        trained[name] = (weights, spikes)
    # Test patterns are constructed only after training has completed.
    drive, labels, patterns = _test_drive(pairs, TEST_SEED)
    results = {}
    for name, (weights, spikes) in trained.items():
        results[name] = _evaluate(base, weights, drive, labels)
        results[name]["training_spike_counts"] = spikes
    gain = results["paired_a"]["accuracy"] - results["fixed_trained"]["accuracy"]
    reversal = results["reversed_b"]["negative_response_rate"] > results["reversed_b"]["positive_response_rate"]
    return {
        "experiment_kind": "synthetic-arrival-stdp-cue-association-v1",
        "environment": _metadata(torch.device("cpu")),
        "protocol": {
            "quick": quick, "training_epochs": epochs, "training_block_steps": 320,
            "test_seed": TEST_SEED, "test_pairs": pairs, "dt_ms": DT_MS,
            "cue_delay_steps": 2, "heldout_patterns": patterns,
            "readout_window_steps": [5, 70], "test_teacher": False, "test_plasticity": False,
            "minimum_accuracy": MIN_ACCURACY, "minimum_gain_vs_fixed": MIN_GAIN,
            "requires_reversed_control": True,
        },
        "results": results,
        "accuracy_gain_vs_fixed": gain,
        "reversed_control_prefers_b": reversal,
        "acceptance": ("not_evaluated_quick" if quick else
                       "passed" if results["paired_a"]["accuracy"] >= MIN_ACCURACY
                       and gain >= MIN_GAIN and reversal else "failed"),
        "limitations": [
            "Three-neuron engineered circuit with an external teacher signal, not autonomous learning.",
            "Held-out jittered pulse schedules and amplitudes test only this synthetic association.",
            "Frozen learned weights transferred to reset state; not a biological retention-duration test.",
            "No reward-modulated, language, sensory, cognitive or broad generalization claim.",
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
