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
from core.heterogeneous_adex_circuit import HeterogeneousCircuitConfiguration, HeterogeneousCircuitState, simulate_heterogeneous_circuit
from core.sparse_connectivity import SparseConnectivity
from core.prepared_heterogeneous_circuit import PreparedFixedCircuit
from evaluation.matched_neural_step_benchmark import _metadata, _sync, run_benchmarks as matched_benchmarks

SEED = 20261223
DT_MS = .2
SIZES = (128, 1024, 4096)


def workload(count: int, steps: int, device: torch.device, *, edges_per_neuron: int = 16):
    if type(edges_per_neuron) is not int or not 1 <= edges_per_neuron <= 16:
        raise ValueError("synthetic edges_per_neuron must be 1..16")
    rng = torch.Generator(device="cpu").manual_seed(SEED + count)
    edges = count * edges_per_neuron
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


def _assert_sections(actual, expected, *, rtol=1e-5, atol=1e-5):
    if isinstance(expected, dict):
        if actual.keys() != expected.keys():
            raise AssertionError("checkpoint fields mismatch")
        for key in expected:
            _assert_sections(actual[key], expected[key], rtol=rtol, atol=atol)
    elif torch.is_tensor(expected):
        torch.testing.assert_close(actual.cpu(), expected.cpu(), rtol=rtol, atol=atol)
    elif actual != expected:
        raise AssertionError("checkpoint metadata mismatch")


def _parity(config, drive, trace, modulator=None):
    # Compare checkpoint continuation for every workload on the same device.
    split = drive.shape[0] // 2
    a = simulate_heterogeneous_circuit(config, drive[:split],
                                       modulator=None if modulator is None else modulator[:split])
    restored = HeterogeneousCircuitState.from_sections(a.final_state.to_sections(config), config,
                                                       expected_logical_step=split)
    b = simulate_heterogeneous_circuit(config, drive[split:], initial_state=restored,
                                       modulator=None if modulator is None else modulator[split:])
    for field in ("voltage_mV", "adaptation_pA", "excitatory_current_pA", "inhibitory_current_pA"):
        torch.testing.assert_close(torch.cat((getattr(a, field), getattr(b, field))),
                                   getattr(trace, field), rtol=1e-5, atol=1e-5)
    if not torch.equal(torch.cat((a.spikes, b.spikes)), trace.spikes):
        raise AssertionError("checkpoint continuation spike mismatch")
    _assert_sections(b.final_state.to_sections(config), trace.final_state.to_sections(config))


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


def _measure(config, drive, *, warmup: int, runs: int, modulator=None):
    dev = drive.device
    # Correctness and warmup outside timing; all timed calls include state
    # allocation, integration, projection and trace/checkpoint materialization.
    trace = simulate_heterogeneous_circuit(config, drive, modulator=modulator)
    _parity(config, drive, trace, modulator)
    spikes = int(trace.spikes.sum().item())
    plastic = trace.final_state.plasticity
    learning = None
    if plastic is not None:
        diff = (plastic.weights_nS - config.connectivity.weights_nS).abs()
        if torch.any(diff[:, config.connectivity.is_inhibitory] != 0):
            raise AssertionError("inhibitory weights changed")
        learning = {"changed_batch_edges": int((diff > 0).sum()),
                    "max_abs_change_nS": float(diff.max()) if diff.numel() else 0.,
                    "plasticity_checkpoint_tensor_bytes": sum(t.numel() * t.element_size()
                                                              for t in vars(plastic).values())}
        del diff
    del trace, plastic
    for _ in range(warmup):
        simulate_heterogeneous_circuit(config, drive, modulator=modulator)
        _sync(dev)
    samples = []
    for _ in range(runs):
        _sync(dev)
        start = time.perf_counter()
        result = simulate_heterogeneous_circuit(config, drive, modulator=modulator)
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
        result = simulate_heterogeneous_circuit(config, drive, modulator=modulator)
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
        "learning": learning,
    }


def _assert_prepared_equal(reference, candidate):
    errors = {}
    for field in ("voltage_mV", "adaptation_pA", "excitatory_current_pA", "inhibitory_current_pA"):
        actual, expected = getattr(candidate, field), getattr(reference, field)
        torch.testing.assert_close(actual, expected, rtol=1e-4, atol=2e-3)
        errors[field] = (actual - expected).abs().max().item()
    if not torch.equal(candidate.spikes, reference.spikes):
        raise AssertionError("prepared circuit spike mismatch")
    for field in ("pending_excitatory_nS", "pending_inhibitory_nS"):
        torch.testing.assert_close(getattr(candidate.final_state, field), getattr(reference.final_state, field),
                                   rtol=1e-4, atol=2e-3)
    if candidate.final_state.config_fingerprint != reference.final_state.config_fingerprint:
        raise AssertionError("prepared checkpoint fingerprint mismatch")
    if candidate.final_state.neuron.logical_step != reference.final_state.neuron.logical_step:
        raise AssertionError("prepared logical step mismatch")
    return errors


def _compare_prepared(config, drive, *, warmup, runs, reference_seconds):
    device = drive.device
    prepared = PreparedFixedCircuit(config)
    reference = simulate_heterogeneous_circuit(config, drive)
    candidate = prepared.simulate(drive)
    errors = _assert_prepared_equal(reference, candidate)
    split = drive.shape[0] // 2
    first = prepared.simulate(drive[:split])
    rest = prepared.simulate(drive[split:], initial_state=first.final_state)
    for field in ("voltage_mV", "adaptation_pA", "excitatory_current_pA", "inhibitory_current_pA"):
        torch.testing.assert_close(torch.cat((getattr(first, field), getattr(rest, field))),
                                   getattr(candidate, field), rtol=1e-4, atol=2e-3)
    if not torch.equal(torch.cat((first.spikes, rest.spikes)), candidate.spikes):
        raise AssertionError("prepared checkpoint spike mismatch")
    del reference, candidate, first, rest

    def measure(fn):
        for _ in range(warmup):
            fn()
            _sync(device)
        samples = []
        for _ in range(runs):
            _sync(device)
            start = time.perf_counter()
            result = fn()
            _sync(device)
            samples.append(time.perf_counter() - start)
            del result
        return statistics.median(samples), samples

    cold, cold_samples = measure(lambda: PreparedFixedCircuit(config).simulate(drive))
    cached, cached_samples = measure(lambda: prepared.simulate(drive))
    return {"neurons": drive.shape[-1], "reference_seconds": reference_seconds,
            "prepared_cold_seconds": cold, "prepared_cached_seconds": cached,
            "prepared_cold_samples_seconds": cold_samples, "prepared_cached_samples_seconds": cached_samples,
            "cold_speedup": reference_seconds / cold, "cached_speedup": reference_seconds / cached,
            "max_abs_trace_errors": errors, "spike_mismatches": 0, "checkpoint_continuation": "passed"}


def _profile_scalar_calls():
    # CPU-side operator counts (not an accelerator timing or a direct stall
    # measurement). A scalar materialization on a device may require a sync.
    cfg, drive = workload(32, 16, torch.device("cpu"))
    prepared = PreparedFixedCircuit(cfg)
    counts = {}
    for name, fn in (("reference", lambda: simulate_heterogeneous_circuit(cfg, drive)),
                     ("prepared_cached", lambda: prepared.simulate(drive))):
        with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU]) as prof:
            fn()
        events = {x.key: x.count for x in prof.key_averages()}
        counts[name] = {key: events.get(key, 0) for key in ("aten::item", "aten::_local_scalar_dense")}
    return counts


def run(device: torch.device, *, warmup=2, runs=3, quick=False, include_matched=False, compare_prepared=False):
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
        measured = _measure(cfg, drive, warmup=warmup, runs=runs)
        report["results"].append(measured)
        if compare_prepared:
            report.setdefault("prepared_comparison", []).append(
                _compare_prepared(cfg, drive, warmup=warmup, runs=runs,
                                  reference_seconds=measured["median_seconds"]))
    if compare_prepared and device.type == "cpu":
        report["cpu_scalar_operator_profile"] = _profile_scalar_calls()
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
    parser.add_argument("--compare-prepared", action="store_true")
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
                     quick=args.quick, include_matched=args.include_matched, compare_prepared=args.compare_prepared)
    output = json.dumps(report, indent=2, allow_nan=False)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(output + "\n", encoding="utf-8")
    print(output)


if __name__ == "__main__":
    main()
