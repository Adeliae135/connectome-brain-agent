"""Bounded streaming performance benchmark, not a biological or task evaluation.

Each chunk retains only its final checkpoint for the next call. Reference and
prepared paths are compared at every boundary, including a serialized-state
restore. Timings exclude parity and serialization but include runtime checks.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import statistics
import threading
import time
from unittest.mock import patch

import torch

from core.heterogeneous_adex import HeterogeneousAdExConfiguration
from core.heterogeneous_adex_circuit import (
    HeterogeneousCircuitConfiguration, HeterogeneousCircuitState, simulate_heterogeneous_circuit,
)
from core.prepared_heterogeneous_circuit import PreparedFixedCircuit, PreparedLearningCircuit
from evaluation.heterogeneous_circuit_benchmark import DT_MS, SEED, _assert_sections, _sync, psutil
from evaluation.heterogeneous_learning_benchmark import condition, learning_workload, MODES
from evaluation.matched_neural_step_benchmark import _metadata

SCALE_SIZES = (4096, 16384, 65536)
FIELDS = ("voltage_mV", "adaptation_pA", "excitatory_current_pA", "inhibitory_current_pA")


def _bounds(sizes, steps, chunk_steps, runs, modes):
    if not 1 <= len(sizes) <= 4 or len(set(sizes)) != len(sizes) or any(
            type(n) is not int or not 1 <= n <= 65536 for n in sizes):
        raise ValueError("use one to four unique sizes between 1 and 65536")
    if type(steps) is not int or type(chunk_steps) is not int or not 16 <= steps <= 64:
        raise ValueError("steps must be between 16 and 64")
    if not 1 <= chunk_steps < steps or type(runs) is not int or not 1 <= runs <= 5:
        raise ValueError("chunk_steps must be smaller than steps; runs between 1 and 5")
    if not modes or len(set(modes)) != len(modes) or any(m not in MODES for m in modes):
        raise ValueError("use unique known modes")


def _tensor_bytes(sections):
    if torch.is_tensor(sections):
        return sections.numel() * sections.element_size()
    if isinstance(sections, dict):
        return sum(_tensor_bytes(v) for v in sections.values())
    return 0


def _chunks(drive, signal, chunk_steps):
    for start in range(0, drive.shape[0], chunk_steps):
        end = min(start + chunk_steps, drive.shape[0])
        yield end, drive[start:end], None if signal is None else signal[start:end]


def _ref(cfg):
    def call(current, *, initial_state=None, modulator=None):
        return simulate_heterogeneous_circuit(cfg, current, initial_state=initial_state, modulator=modulator)
    return call


def _prepare(cfg, *, recheck_configuration=False):
    if cfg.plasticity_parameters is not None:
        return PreparedLearningCircuit(cfg,recheck_configuration=recheck_configuration).simulate
    prepared = PreparedFixedCircuit(cfg,recheck_configuration=recheck_configuration)

    def call(current, *, initial_state=None, modulator=None):
        return prepared.simulate(current, initial_state=initial_state)
    return call


def _check(cfg, drive, signal, chunk_steps, ref, prepared):
    old = new = None
    spikes = 0
    errors = dict.fromkeys(FIELDS, 0.)
    restored = False
    trace_bytes = 0
    for end, current, reward in _chunks(drive, signal, chunk_steps):
        a = ref(current, initial_state=old, modulator=reward)
        b = prepared(current, initial_state=new, modulator=reward)
        for field in FIELDS:
            x, y = getattr(b, field), getattr(a, field)
            torch.testing.assert_close(x, y, rtol=1e-4, atol=2e-3)
            errors[field] = max(errors[field], float((x-y).abs().max()))
        if not torch.equal(a.spikes, b.spikes):
            raise AssertionError("streaming spike mismatch")
        spikes += int(a.spikes.sum())
        trace_bytes = max(trace_bytes, sum(
            getattr(b, f).numel() * getattr(b, f).element_size()
            for f in (*FIELDS, "spikes")))
        ra, rb = a.final_state.to_sections(cfg), b.final_state.to_sections(cfg)
        _assert_sections(rb, ra, rtol=1e-4, atol=2e-3)
        old, new = a.final_state, b.final_state
        if not restored and end < drive.shape[0]:
            new = HeterogeneousCircuitState.from_sections(rb, cfg, expected_logical_step=end)
            restored = True
        checkpoint_bytes = _tensor_bytes(rb)
        del a, b, ra, rb
    if not restored:
        raise AssertionError("require at least one restored boundary")
    changed = None
    if new.plasticity is not None:
        diff = (new.plasticity.weights_nS - cfg.connectivity.weights_nS).abs()
        if torch.any(diff[:, cfg.connectivity.is_inhibitory] != 0):
            raise AssertionError("inhibitory weights changed")
        changed = int(diff.count_nonzero())
        if not changed:
            raise AssertionError("stress workload did not exercise learning")
    return {"full_checkpoint_parity": "passed", "checkpoint_restore_continuation": "passed",
            "max_abs_trace_errors": errors, "spike_mismatches": 0,
            "spikes": spikes, "spike_fraction": spikes / drive.numel(),
            "changed_batch_edges": changed, "checkpoint_tensor_bytes": checkpoint_bytes,
            "max_chunk_trace_tensor_bytes": trace_bytes}


def _stream(call, drive, signal, chunk_steps):
    state = None
    for _, current, reward in _chunks(drive, signal, chunk_steps):
        trace = call(current, initial_state=state, modulator=reward)
        state = trace.final_state
        del trace
    return state


def _measure(call, drive, signal, chunk_steps, runs):
    device = drive.device
    samples = []
    for _ in range(runs):
        _sync(device)
        start = time.perf_counter()
        final = _stream(call, drive, signal, chunk_steps)
        _sync(device)
        samples.append(time.perf_counter()-start)
        del final
    # Separate memory pass; do not retain full trace across the chunks.
    proc = psutil.Process() if psutil is not None else None
    baseline = proc.memory_info().rss if proc else None
    rss = [baseline] if proc else []
    stop = threading.Event()

    def sample():
        while not stop.wait(.005):
            rss.append(proc.memory_info().rss)

    worker = threading.Thread(target=sample)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    if proc:
        worker.start()
    try:
        final = _stream(call, drive, signal, chunk_steps)
        _sync(device)
        if proc:
            rss.append(proc.memory_info().rss)
        cuda = torch.cuda.max_memory_allocated(device) if device.type == "cuda" else None
        mps = torch.mps.current_allocated_memory() if device.type == "mps" else None
    finally:
        stop.set()
        if proc:
            worker.join()
    del final
    elapsed = statistics.median(samples)
    return {"median_seconds": elapsed, "samples_seconds": samples,
            "neuron_steps_per_second": drive.numel()/elapsed,
            "simulated_ms_per_wall_second": drive.shape[0]*DT_MS/elapsed,
            "host_rss_baseline_bytes": baseline, "host_rss_sampled_peak_bytes": max(rss) if rss else None,
            "cuda_peak_allocated_bytes": cuda, "mps_live_allocated_bytes": mps}


def _profile_fingerprints(call, drive, signal, chunk_steps):
    # Separate instrumented run. Circuit timer includes nested neuron calls,
    # so the categories are not additive.
    stats = {key: {"calls": 0, "inclusive_seconds": 0.} for key in ("circuit", "neuron")}
    def wrap(original, key):
        def measured(self, *args, **kwargs):
            start = time.perf_counter()
            try:
                return original(self, *args, **kwargs)
            finally:
                stats[key]["calls"] += 1
                stats[key]["inclusive_seconds"] += time.perf_counter()-start
        return measured
    with patch.object(HeterogeneousCircuitConfiguration,"fingerprint",
                      wrap(HeterogeneousCircuitConfiguration.fingerprint,"circuit")), patch.object(
                          HeterogeneousAdExConfiguration,"fingerprint",
                          wrap(HeterogeneousAdExConfiguration.fingerprint,"neuron")):
        _sync(drive.device)
        start = time.perf_counter()
        state = _stream(call,drive,signal,chunk_steps)
        _sync(drive.device)
        elapsed = time.perf_counter()-start
        del state
    return {"stream_seconds": elapsed, **stats}


def run(device, *, sizes=SCALE_SIZES, steps=16, chunk_steps=8, runs=1,
        modes=("fixed", "competitive"), compare_rehash=False):
    _bounds(sizes, steps, chunk_steps, runs, modes)
    report = {"benchmark_kind": "heterogeneous_adex_streaming_scaling_v1",
              "environment": _metadata(device),
              "configuration": {"seed": SEED, "steps": steps, "chunk_steps": chunk_steps,
                                "runs": runs, "edges_per_cell": 16, "dt_ms": DT_MS,
                                "substeps": 2, "dtype": "float32", "batch": 1},
              "results": [],
              "limitations": ["Synthetic pulsed stress, not task accuracy, biological fidelity or energy.",
                              "Full drive is pre-generated; traces retained only per chunk.",
                              "Timing after parity warmup, includes runtime validation but not parity or serialization.",
                              "RSS sampled in separate pass includes Python/allocator overhead; MPS live is not peak.",
                              "Checkpoint and trace tensor bytes exclude allocator and Python overhead."]}
    if device.type == "cuda":
        report["environment"]["cuda_device_name"] = torch.cuda.get_device_name(device)
    for count in sizes:
        start = time.perf_counter()
        base, drive, rewards, budget = learning_workload(count, steps, device)
        _sync(device)
        workload_seconds = time.perf_counter()-start
        for mode in modes:
            cfg, signal = condition(base, rewards, budget, mode)
            _sync(device)
            start = time.perf_counter()
            fingerprint = cfg.fingerprint()
            _sync(device)
            fingerprint_seconds = time.perf_counter()-start
            start = time.perf_counter()
            prepared = _prepare(cfg)
            _sync(device)
            preparation_seconds = time.perf_counter()-start
            ref = _ref(cfg)
            parity = _check(cfg, drive, signal, chunk_steps, ref, prepared)
            reference = _measure(ref, drive, signal, chunk_steps, runs)
            cached = _measure(prepared, drive, signal, chunk_steps, runs)
            row = {
                "neurons": count, "edges": cfg.connectivity.edge_count, "mode": mode,
                "workload_seconds": workload_seconds, "configuration_fingerprint": fingerprint,
                "single_fingerprint_seconds": fingerprint_seconds,
                "preparation_seconds": preparation_seconds,
                "chunks": (steps+chunk_steps-1)//chunk_steps,
                "reference": reference, "prepared": cached,
                "cached_speedup": reference["median_seconds"]/cached["median_seconds"], **parity}
            if compare_rehash:
                rehash = _prepare(cfg,recheck_configuration=True)
                _check(cfg,drive,signal,chunk_steps,rehash,prepared)
                full = _measure(rehash,drive,signal,chunk_steps,runs)
                row["full_rehash_comparison"] = {
                    "full_rehash": full,
                    "speedup": full["median_seconds"]/cached["median_seconds"],
                    "complete_parity": "passed",
                    "rehash_fingerprint_profile": _profile_fingerprints(rehash,drive,signal,chunk_steps),
                    "bound_fingerprint_profile": _profile_fingerprints(prepared,drive,signal,chunk_steps)}
                del rehash
            report["results"].append(row)
            del prepared, ref, cfg
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cpu", "mps", "cuda"), default="cpu")
    parser.add_argument("--sizes", nargs="+", type=int, default=SCALE_SIZES)
    parser.add_argument("--modes", nargs="+", choices=MODES, default=("fixed", "competitive"))
    parser.add_argument("--steps", type=int, default=16)
    parser.add_argument("--chunk-steps", type=int, default=8)
    parser.add_argument("--runs", type=int, default=1)
    parser.add_argument("--compare-rehash", action="store_true",
                        help="same guarded prepared kernel with complete configuration rehash at boundaries")
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if not 1 <= args.threads <= 8:
        parser.error("--threads must be between 1 and 8")
    torch.set_num_threads(args.threads)
    device = torch.device(args.device)
    if ((device.type == "cuda" and not torch.cuda.is_available())
            or (device.type == "mps" and not torch.backends.mps.is_available())):
        raise RuntimeError(f"requested device {device} unavailable; no CPU fallback")
    report = run(device, sizes=args.sizes, steps=args.steps, chunk_steps=args.chunk_steps,
                 runs=args.runs, modes=args.modes, compare_rehash=args.compare_rehash)
    output = json.dumps(report, indent=2, allow_nan=False)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(output+"\n", encoding="utf-8")
    print(output)


if __name__ == "__main__":
    main()
