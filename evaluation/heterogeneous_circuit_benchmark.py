"""Bounded cross-platform benchmark of the fixed-weight delayed AdEx reference.

All workloads are synthetic, use deterministic CPU-generated inputs, and time
the complete circuit call, including trace collection and checkpoint creation.
"""
from __future__ import annotations

import argparse
from dataclasses import replace
import json
from pathlib import Path
import statistics
import threading
import time

try:
    import psutil
except ImportError:  # Optional measurement dependency; benchmark CI installs it.
    psutil = None
import torch

from core.adaptive_dynamics import AdExParameters
from core.heterogeneous_adex import HeterogeneousAdExConfiguration
from core.heterogeneous_adex_circuit import HeterogeneousCircuitConfiguration, simulate_heterogeneous_circuit
from core.sparse_connectivity import SparseConnectivity
from evaluation.matched_neural_step_benchmark import _metadata, _sync, run_benchmarks as matched_benchmarks

SEED = 20261223
DT_MS = .2
SIZES = (128, 1024, 4096)


def workload(count: int, steps: int, device: torch.device):
    rng = torch.Generator(device="cpu").manual_seed(SEED + count)
    edges = count * 16
    pre = torch.randint(count, (edges,), generator=rng)
    post = torch.randint(count, (edges,), generator=rng)
    weights = torch.full((edges,), .25)
    # Polarity belongs to the presynaptic cell, not a random individual edge.
    inhibitory = pre.remainder(5).eq(0)
    graph = SparseConnectivity(pre.to(device), post.to(device), weights.to(device),
                               inhibitory.to(device), count, count)
    neuron_ids = tuple(f"synthetic-{i}" for i in range(count))
    params = tuple(AdExParameters(capacitance_pF=100. + 25. * (i % 5),
                                  leak_conductance_nS=5. + i % 5) for i in range(count))
    config = HeterogeneousCircuitConfiguration(
        HeterogeneousAdExConfiguration(neuron_ids, params), graph,
        tuple(1 + i % 4 for i in range(edges)), DT_MS, substeps=2,
    )
    drive = torch.full((steps, 1, count), 50.)
    driven = torch.rand(count, generator=rng) < .2
    drive[:, :, driven] = 900.
    return config, drive.to(device)


def _parity(config, drive, trace):
    # Compare checkpoint continuation for every workload on the same device.
    split = drive.shape[0] // 2
    a = simulate_heterogeneous_circuit(config, drive[:split])
    b = simulate_heterogeneous_circuit(config, drive[split:], initial_state=a.final_state)
    for field in ("voltage_mV", "adaptation_pA", "excitatory_current_pA", "inhibitory_current_pA"):
        torch.testing.assert_close(torch.cat((getattr(a, field), getattr(b, field))),
                                   getattr(trace, field), rtol=1e-5, atol=1e-5)
    if not torch.equal(torch.cat((a.spikes, b.spikes)), trace.spikes):
        raise AssertionError("checkpoint continuation spike mismatch")


def _cpu_parity(device):
    # Tiny controlled reference case, independent of timing workloads.
    cfg, drive = workload(32, 16, torch.device("cpu"))
    ref = simulate_heterogeneous_circuit(cfg, drive)
    if device.type == "cpu":
        return {"status": "cpu_reference"}
    g = cfg.connectivity
    graph = SparseConnectivity(g.pre_indices.to(device), g.post_indices.to(device),
                               g.weights_nS.to(device), g.is_inhibitory.to(device), g.n_pre, g.n_post)
    out = simulate_heterogeneous_circuit(replace(cfg, connectivity=graph), drive.to(device))
    errors = {}
    for field in ("voltage_mV", "adaptation_pA", "excitatory_current_pA", "inhibitory_current_pA"):
        actual, expected = getattr(out, field).cpu(), getattr(ref, field)
        torch.testing.assert_close(actual, expected, rtol=1e-4, atol=2e-3)
        errors[field] = (actual - expected).abs().max().item()
    mismatch = int((out.spikes.cpu() != ref.spikes).sum())
    if mismatch:
        raise AssertionError(f"accelerator reference spike mismatches: {mismatch}")
    return {"status": "passed", "max_abs_errors": errors, "spike_mismatches": mismatch}


def _measure(config, drive, *, warmup: int, runs: int):
    dev = drive.device
    # Correctness and warmup outside timing; all timed calls include state
    # allocation, integration, projection and trace/checkpoint materialization.
    trace = simulate_heterogeneous_circuit(config, drive)
    _parity(config, drive, trace)
    spikes = int(trace.spikes.sum().item())
    del trace
    for _ in range(warmup):
        simulate_heterogeneous_circuit(config, drive)
        _sync(dev)
    samples = []
    for _ in range(runs):
        _sync(dev)
        start = time.perf_counter()
        result = simulate_heterogeneous_circuit(config, drive)
        _sync(dev)
        samples.append(time.perf_counter() - start)
        del result
    # Sample process RSS in a separate run to avoid perturbing latency.
    proc = psutil.Process() if psutil is not None else None
    baseline = proc.memory_info().rss if proc is not None else None
    readings = [baseline] if baseline is not None else []
    stop = threading.Event()

    def sample_rss():
        while not stop.wait(.005):
            readings.append(proc.memory_info().rss)

    if dev.type == "cuda":
        torch.cuda.reset_peak_memory_stats(dev)
    worker = threading.Thread(target=sample_rss)
    if proc is not None:
        worker.start()
    try:
        result = simulate_heterogeneous_circuit(config, drive)
        _sync(dev)
        if proc is not None:
            readings.append(proc.memory_info().rss)
        cuda_peak = torch.cuda.max_memory_allocated(dev) if dev.type == "cuda" else None
        mps_live = torch.mps.current_allocated_memory() if dev.type == "mps" else None
    finally:
        stop.set()
        if proc is not None:
            worker.join()
    del result
    elapsed = statistics.median(samples)
    nsteps = drive.numel()
    return {
        "neurons": drive.shape[-1], "batch": drive.shape[1], "steps": drive.shape[0],
        "edges": config.connectivity.edge_count, "median_seconds": elapsed,
        "samples_seconds": samples, "neuron_steps_per_second": nsteps / elapsed,
        "simulated_ms_per_wall_second": drive.shape[0] * DT_MS / elapsed,
        "spikes": spikes, "spike_fraction": spikes / nsteps,
        "host_rss_baseline_bytes": baseline, "host_rss_sampled_peak_bytes": max(readings) if readings else None,
        "cuda_peak_allocated_bytes": cuda_peak, "mps_live_allocated_bytes": mps_live,
        "checkpoint_continuation": "passed",
    }


def run(device: torch.device, *, warmup=2, runs=3, quick=False, include_matched=False):
    if runs < 1 or warmup < 0:
        raise ValueError("invalid benchmark repetition counts")
    sizes = (32,) if quick else SIZES
    steps = 8 if quick else 64
    report = {
        "benchmark_kind": "heterogeneous_adex_fixed_delay_v1",
        "environment": _metadata(device),
        "configuration": {"seed": SEED, "dt_ms": DT_MS, "substeps": 2,
                          "dtype": "float32", "warmup": warmup, "runs": runs},
        "limitations": [
            "Synthetic engineering workload; not a cognitive or biological validation.",
            "End-to-end reference API time includes topology validation, host fingerprint and trace output.",
            "RSS is a sampled process peak in a separate run, not tensor-only or system RAM.",
            "MPS live allocation is not a peak and is not directly comparable with CUDA peak.",
            "Virtualized runners are not dedicated hardware benchmarks; no energy or M1 Max claim.",
        ],
        "accelerator_parity": _cpu_parity(device),
        "results": [],
    }
    if device.type == "cuda":
        report["environment"]["cuda_device_name"] = torch.cuda.get_device_name(device)
    for count in sizes:
        cfg, drive = workload(count, steps, device)
        report["results"].append(_measure(cfg, drive, warmup=warmup, runs=runs))
    if include_matched:
        report["matched_dense_sparse"] = matched_benchmarks(device=device, warmup=warmup, runs=runs, quick=quick)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cpu", "mps", "cuda"), default="cpu")
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--runs", type=int, default=3)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--include-matched", action="store_true")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        report = {"status": "unavailable", "environment": _metadata(device)}
    elif device.type == "mps" and not torch.backends.mps.is_available():
        report = {"status": "unavailable", "environment": _metadata(device)}
    else:
        report = run(device, warmup=args.warmup, runs=args.runs,
                     quick=args.quick, include_matched=args.include_matched)
    output = json.dumps(report, indent=2, allow_nan=False)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(output + "\n", encoding="utf-8")
    print(output)


if __name__ == "__main__":
    main()
