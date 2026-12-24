"""Matched full-trace fixed circuit benchmark for exact shared AdEx cohorts."""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import statistics
import time

import torch

from evaluation.quiescent_cohort_adex import CohortFixedCircuit
from core.prepared_heterogeneous_circuit import PreparedFixedCircuit
from evaluation.heterogeneous_circuit_benchmark import _sync
from evaluation.heterogeneous_learning_benchmark import learning_workload, condition
from evaluation.heterogeneous_learning_scaling import _ref, _stream, _measure
from evaluation.heterogeneous_realtime_profile import activity, parity
from evaluation.fused_active_projection_benchmark import sparse_drive
from evaluation.matched_neural_step_benchmark import _metadata

STEPS = 16


def adapter(circuit, counts=None):
    def call(current, *, initial_state=None, modulator=None):
        if modulator is not None:
            raise ValueError("fixed circuit cannot have modulator")
        trace = circuit.simulate(current, initial_state=initial_state)
        if counts is not None:
            counts.extend(circuit.last_evaluated_counts)
        return trace
    return call


def matched(a, b, drive, chunk, runs):
    device = drive.device
    results = {"dense_neuron": [], "cohort_neuron": []}
    fns = {"dense_neuron": a, "cohort_neuron": b}
    for rep in range(runs):
        order = tuple(fns) if rep % 2 == 0 else tuple(reversed(fns))
        for mode in order:
            _sync(device)
            start = time.perf_counter()
            state = _stream(fns[mode], drive, None, chunk)
            _sync(device)
            elapsed = time.perf_counter() - start
            del state
            if not math.isfinite(elapsed) or elapsed <= 0:
                raise AssertionError("invalid benchmark timing")
            results[mode].append(elapsed)
    return {k: {"samples_seconds": times, "median_seconds": statistics.median(times),
                "steps_s": STEPS / statistics.median(times)} for k, times in results.items()}


@torch.no_grad()
def run(device, *, sizes=(4096, 65536), chunks=(8, 16), runs=4):
    if not sizes or len(sizes) > 2 or len(set(sizes)) != len(sizes) or any(
            type(n) is not int or not 1 <= n <= 65536 for n in sizes):
        raise ValueError("invalid bounded sizes")
    if not chunks or len(set(chunks)) != len(chunks) or any(c not in (8, 16) for c in chunks):
        raise ValueError("invalid chunks")
    if type(runs) is not int or not 1 <= runs <= 6:
        raise ValueError("invalid runs")
    if device.type not in ("cpu", "mps", "cuda") or (
            device.type == "mps" and not torch.backends.mps.is_available()) or (
            device.type == "cuda" and not torch.cuda.is_available()):
        raise RuntimeError("requested hardware unavailable; no fallback")
    report = {"benchmark_kind": "cohort_adex_full_trace_v1", "environment": _metadata(device),
              "rows": [], "limitations": [
                  "Synthetic fixed-weight batch-one, existing sparse projection on both paths.",
                  "Common baseline 50 pA is exact-checked each step; other cells evolve individually.",
                  "Count is actual neuron Euler evaluations including background cohorts, not total FLOPs.",
                  "Full dense trace, conductance, input scans and checkpoint remain O(N).",
                  "Do not infer biological or LLM-level performance; no default promotion."]}
    for n in sizes:
        cfg, stress, reward, budget = learning_workload(n, STEPS, device)
        cfg, _ = condition(cfg, reward, budget, "fixed")
        dense = PreparedFixedCircuit(cfg, projection_mode="fused_active_csr_i32")
        cohort = CohortFixedCircuit(cfg, background_current_pA=50.)
        a, b = adapter(dense), adapter(cohort)
        for regime in ("sparse", "stress"):
            drive = sparse_drive(stress) if regime == "sparse" else stress
            ref = _ref(cfg)(drive)
            act = activity(cfg, ref, STEPS)
            for chunk in chunks:
                counts = []
                checks = {"dense_neuron": parity(cfg, ref, a, drive, None, chunk),
                          "cohort_neuron": parity(cfg, ref, adapter(cohort, counts), drive, None, chunk)}
                if len(counts) != STEPS or any(not 1 <= c <= n for c in counts):
                    raise AssertionError("invalid realized neuron evaluation counts")
                timed = matched(a, b, drive, chunk, runs)
                memory = {k: _measure(fn, drive, None, chunk, 1) for k, fn in
                          (("dense_neuron", a), ("cohort_neuron", b))}
                # The memory pass has independent timing; don't substitute it
                # for the paired latency samples.
                memory = {k: {x: v for x, v in row.items() if "bytes" in x}
                          for k, row in memory.items()}
                ratios = [x/y for x,y in zip(timed["dense_neuron"]["samples_seconds"],
                                             timed["cohort_neuron"]["samples_seconds"], strict=True)]
                report["rows"].append({
                    "neurons": n, "edges": cfg.connectivity.edge_count, "chunk": chunk,
                    "activity_regime": regime, "activity": act,
                    "cohort_count": cohort.cohort_dynamics.cohorts,
                    "evaluated_neuron_counts": counts,
                    "evaluated_fraction": sum(counts)/(n*STEPS),
                    "parity": checks, "timing": timed, "memory": memory,
                    "paired_speed_ratios": ratios,
                    "cohort_vs_dense": timed["cohort_neuron"]["steps_s"]/timed["dense_neuron"]["steps_s"],
                })
            del ref
    return report


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--device", choices=("cpu", "mps", "cuda"), required=True)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    torch.set_num_threads(2)
    result = run(torch.device(args.device))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    rendered = json.dumps(result, indent=2, allow_nan=False)
    args.output.write_text(rendered+"\n", encoding="utf-8")
    print(rendered)


if __name__ == "__main__":
    main()
