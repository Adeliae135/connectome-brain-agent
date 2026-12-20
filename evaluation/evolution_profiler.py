"""Reproducible cost profiling and benchmark-report ingestion for evolution.

The profiler records measured execution costs. It never infers cognitive
quality or biological fidelity from runtime measurements.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
import json
import math
import os
import platform
import statistics
import time
import tracemalloc
from typing import Any, Callable, Mapping, Optional

import torch


class ProfilingError(ValueError):
    """Raised when a measurement or benchmark report is not comparable."""


@dataclass(frozen=True)
class CostMeasurement:
    schema_version: str
    benchmark_id: str
    environment_fingerprint: str
    environment: Mapping[str, Any]
    configuration: Mapping[str, Any]
    warmup_runs: int
    measured_runs: int
    median_latency_ms: float
    mean_latency_ms: float
    p95_latency_ms: float
    min_latency_ms: float
    max_latency_ms: float
    operation_count_per_run: Optional[float]
    python_peak_allocated_bytes: Optional[int]
    accelerator_peak_allocated_bytes: Optional[int]
    counters: Mapping[str, Any]

    def __post_init__(self) -> None:
        if not self.benchmark_id.strip():
            raise ProfilingError("benchmark_id must not be empty")
        if self.measured_runs < 1 or self.warmup_runs < 0:
            raise ProfilingError("invalid warmup_runs or measured_runs")
        for name in (
            "median_latency_ms", "mean_latency_ms", "p95_latency_ms",
            "min_latency_ms", "max_latency_ms",
        ):
            value = getattr(self, name)
            if not math.isfinite(value) or value < 0:
                raise ProfilingError(f"{name} must be finite and non-negative")
        if self.operation_count_per_run is not None and (
            not math.isfinite(self.operation_count_per_run)
            or self.operation_count_per_run < 0
        ):
            raise ProfilingError("operation_count_per_run must be finite and non-negative")


def _sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elif device.type == "mps":
        torch.mps.synchronize()


def _environment(device: torch.device) -> dict[str, Any]:
    return {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "machine": platform.machine(),
        "processor": platform.processor() or "unknown",
        "torch": str(torch.__version__),
        "device": str(device),
        "device_type": device.type,
        "logical_cpu_count": os.cpu_count(),
        "torch_num_threads": torch.get_num_threads(),
        "cuda_available": torch.cuda.is_available(),
        "mps_available": bool(
            getattr(torch.backends, "mps", None)
            and torch.backends.mps.is_available()
        ),
        "source_revision": os.environ.get("GITHUB_SHA"),
    }


def _fingerprint(environment: Mapping[str, Any], configuration: Mapping[str, Any]) -> str:
    payload = {"environment": dict(environment), "configuration": dict(configuration)}
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":"), default=str)
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


def profile_callable(
    fn: Callable[[], Any],
    *,
    benchmark_id: str,
    configuration: Mapping[str, Any],
    device: str | torch.device = "cpu",
    warmup_runs: int = 2,
    measured_runs: int = 7,
    operation_count_per_run: Optional[float] = None,
    trace_python_memory: bool = True,
) -> CostMeasurement:
    """Measure one callable with explicit warmups, synchronization, and metadata.

    If fn returns a mapping, its final result is retained as diagnostic counters.
    Operation counts are recorded only when explicitly supplied by the caller.
    Python tracemalloc is not a substitute for total process or tensor memory.
    """
    if not callable(fn):
        raise TypeError("fn must be callable")
    if not isinstance(benchmark_id, str) or not benchmark_id.strip():
        raise ProfilingError("benchmark_id must be a non-empty string")
    if warmup_runs < 0 or measured_runs < 1:
        raise ProfilingError("warmup_runs must be >= 0 and measured_runs >= 1")
    if operation_count_per_run is not None and (
        not math.isfinite(operation_count_per_run) or operation_count_per_run < 0
    ):
        raise ProfilingError("operation_count_per_run must be finite and non-negative")

    target = torch.device(device)
    if target.type == "cuda" and not torch.cuda.is_available():
        raise ProfilingError("CUDA device requested but unavailable")
    if target.type == "mps" and not (
        getattr(torch.backends, "mps", None) and torch.backends.mps.is_available()
    ):
        raise ProfilingError("MPS device requested but unavailable")

    for _ in range(warmup_runs):
        fn()
    _sync(target)

    accelerator_peak: Optional[int] = None
    if target.type == "cuda":
        torch.cuda.reset_peak_memory_stats(target)
    elif target.type == "mps" and hasattr(torch.mps, "driver_allocated_memory"):
        # MPS exposes driver allocation rather than a per-process peak counter.
        accelerator_peak = None

    if trace_python_memory:
        tracemalloc.start()
        tracemalloc.reset_peak()

    samples: list[float] = []
    counters: Mapping[str, Any] = {}
    try:
        for _ in range(measured_runs):
            _sync(target)
            started = time.perf_counter()
            result = fn()
            _sync(target)
            samples.append(time.perf_counter() - started)
            if isinstance(result, Mapping):
                counters = dict(result)
    finally:
        if trace_python_memory and tracemalloc.is_tracing():
            _, python_peak = tracemalloc.get_traced_memory()
            tracemalloc.stop()
        else:
            python_peak = None

    if target.type == "cuda":
        accelerator_peak = int(torch.cuda.max_memory_allocated(target))

    environment = _environment(target)
    config = dict(configuration)
    fingerprint = _fingerprint(environment, config)
    ordered = sorted(samples)
    p95_index = max(0, math.ceil(0.95 * len(ordered)) - 1)
    return CostMeasurement(
        schema_version="1.0",
        benchmark_id=benchmark_id,
        environment_fingerprint=fingerprint,
        environment=environment,
        configuration=config,
        warmup_runs=warmup_runs,
        measured_runs=measured_runs,
        median_latency_ms=statistics.median(samples) * 1000.0,
        mean_latency_ms=statistics.fmean(samples) * 1000.0,
        p95_latency_ms=ordered[p95_index] * 1000.0,
        min_latency_ms=min(samples) * 1000.0,
        max_latency_ms=max(samples) * 1000.0,
        operation_count_per_run=operation_count_per_run,
        python_peak_allocated_bytes=python_peak,
        accelerator_peak_allocated_bytes=accelerator_peak,
        counters=counters,
    )


@dataclass(frozen=True)
class MatchedNeuralStepObservation:
    active_ratio: float
    dense_median_seconds: float
    sparse_median_seconds: float
    configuration: Mapping[str, Any]
    environment: Mapping[str, Any]
    dense_counters: Mapping[str, Any]
    sparse_counters: Mapping[str, Any]
    equivalent: bool

    @property
    def sparse_to_dense_ratio(self) -> float:
        if self.dense_median_seconds == 0:
            return math.inf if self.sparse_median_seconds > 0 else 1.0
        return self.sparse_median_seconds / self.dense_median_seconds


def load_matched_neural_step_report(
    report: Mapping[str, Any],
) -> tuple[MatchedNeuralStepObservation, ...]:
    """Parse the repository's matched Dense/Sparse report with strict pairing."""
    expected_kind = "matched_dense_sparse_projection_conductance_lif"
    if report.get("benchmark_kind") != expected_kind:
        raise ProfilingError("unsupported benchmark_kind")
    configuration = report.get("configuration")
    environment = report.get("environment")
    results = report.get("results")
    if not isinstance(configuration, Mapping) or not isinstance(environment, Mapping):
        raise ProfilingError("report must include configuration and environment mappings")
    if not isinstance(results, list) or not results:
        raise ProfilingError("report results must be a non-empty list")
    required_config = ("batch_size", "n_pre", "n_post", "edge_count", "steps", "dt_ms", "dtype")
    if any(key not in configuration for key in required_config):
        raise ProfilingError("matched benchmark configuration is incomplete")

    paired: dict[float, dict[str, Mapping[str, Any]]] = {}
    for item in results:
        if not isinstance(item, Mapping):
            raise ProfilingError("each benchmark result must be a mapping")
        ratio = item.get("active_ratio")
        name = item.get("name")
        if isinstance(ratio, bool) or not isinstance(ratio, (int, float)):
            raise ProfilingError("active_ratio must be numeric")
        ratio = float(ratio)
        if not math.isfinite(ratio) or not 0.0 <= ratio <= 1.0:
            raise ProfilingError("active_ratio must be within [0, 1]")
        if name not in (
            f"matched_dense_neural_step[active_ratio={ratio:.3f}]",
            f"matched_sparse_neural_step[active_ratio={ratio:.3f}]",
        ):
            raise ProfilingError("unexpected matched benchmark result name")
        mode = "dense" if name.startswith("matched_dense_") else "sparse"
        pair = paired.setdefault(ratio, {})
        if mode in pair:
            raise ProfilingError(f"duplicate {mode} result for active_ratio={ratio}")
        median_seconds = item.get("median_seconds")
        if isinstance(median_seconds, bool) or not isinstance(median_seconds, (int, float)):
            raise ProfilingError("median_seconds must be numeric")
        if not math.isfinite(median_seconds) or median_seconds <= 0:
            raise ProfilingError("median_seconds must be finite and positive")
        pair[mode] = item

    observations = []
    for ratio, pair in sorted(paired.items()):
        if set(pair) != {"dense", "sparse"}:
            raise ProfilingError(f"incomplete Dense/Sparse pair for active_ratio={ratio}")
        dense, sparse = pair["dense"], pair["sparse"]
        dense_eq = dense.get("equivalence")
        sparse_eq = sparse.get("equivalence")
        if not isinstance(dense_eq, Mapping) or not isinstance(sparse_eq, Mapping):
            raise ProfilingError("equivalence metadata is required")
        dense_equivalent = dense_eq.get("equivalent") is True
        sparse_equivalent = sparse_eq.get("equivalent") is True
        if not dense_equivalent or not sparse_equivalent:
            raise ProfilingError(f"Dense/Sparse paths are not equivalent at active_ratio={ratio}")
        if dense_eq != sparse_eq:
            raise ProfilingError("Dense and Sparse equivalence records differ")
        equivalent = True
        observations.append(MatchedNeuralStepObservation(
            active_ratio=ratio,
            dense_median_seconds=float(dense["median_seconds"]),
            sparse_median_seconds=float(sparse["median_seconds"]),
            configuration=dict(configuration),
            environment=dict(environment),
            dense_counters=dict(dense.get("counters") or {}),
            sparse_counters=dict(sparse.get("counters") or {}),
            equivalent=equivalent,
        ))
    return tuple(observations)


def measurement_to_dict(measurement: CostMeasurement) -> dict[str, Any]:
    """Return a JSON-serializable representation of a measurement."""
    return asdict(measurement)


__all__ = [
    "ProfilingError",
    "CostMeasurement",
    "MatchedNeuralStepObservation",
    "profile_callable",
    "load_matched_neural_step_report",
    "measurement_to_dict",
]
