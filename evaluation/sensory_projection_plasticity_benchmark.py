"""Matched benchmark for sensory projection inference and local plasticity."""
from __future__ import annotations

import argparse
from dataclasses import fields, is_dataclass
import json
from pathlib import Path
import platform
import statistics
import time
from typing import Any

import torch
from torch import nn

from core.eligibility_traces import ThreeFactorSTDPParameters
from core.plasticity_engine import LocalPlasticityParameters
from perception.contracts import SensorModality
from perception.projection_plasticity import SensoryProjectionPlasticityRuntime


def _sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elif device.type == "mps":
        torch.mps.synchronize()


def _tensor_bytes(value: Any, seen: set[int] | None = None) -> int:
    if seen is None:
        seen = set()
    if isinstance(value, torch.Tensor):
        identity = id(value)
        if identity in seen:
            return 0
        seen.add(identity)
        return value.numel() * value.element_size()
    if is_dataclass(value) and not isinstance(value, type):
        return sum(_tensor_bytes(getattr(value, f.name), seen) for f in fields(value))
    if isinstance(value, dict):
        return sum(_tensor_bytes(item, seen) for item in value.values())
    if isinstance(value, (tuple, list)):
        return sum(_tensor_bytes(item, seen) for item in value)
    return 0


def _percentile(values: list[float], fraction: float) -> float:
    ordered = sorted(values)
    if not ordered:
        return 0.0
    index = min(len(ordered) - 1, max(0, round((len(ordered) - 1) * fraction)))
    return ordered[index]


def _make_runtime(
    projection: nn.Linear, connectivity_mask: torch.Tensor | None = None
) -> SensoryProjectionPlasticityRuntime:
    return SensoryProjectionPlasticityRuntime(
        {SensorModality.SCREEN: projection},
        connectivity_masks=(
            None if connectivity_mask is None
            else {SensorModality.SCREEN: connectivity_mask}
        ),
        stdp_parameters=ThreeFactorSTDPParameters(
            tau_plus_ms=20.0, tau_minus_ms=20.0, tau_eligibility_ms=500.0,
            a_plus=0.01, a_minus=0.01, learning_rate=0.1,
            weight_min=0.0, weight_max=2.0,
        ),
        local_parameters=LocalPlasticityParameters(
            hebbian_learning_rate=0.001, hebbian_tau_ms=100.0,
        ),
    )


def _activity(width: int, density: float, *, device: torch.device) -> torch.Tensor:
    count = max(1, min(width, round(width * density)))
    result = torch.zeros((1, width), device=device, dtype=torch.float32)
    result[0, :count] = 1.0
    return result


def _measure_case(*, in_features: int, out_features: int, density: float,
                  connectivity_density: float, stream_count: int, warmup: int,
                  runs: int, device: torch.device) -> dict[str, Any]:
    torch.manual_seed(20261221 + in_features + out_features + stream_count)
    baseline = nn.Linear(in_features, out_features, device=device, dtype=torch.float32)
    plastic_projection = nn.Linear(in_features, out_features, device=device, dtype=torch.float32)
    plastic_projection.load_state_dict(baseline.state_dict())
    edge_count = max(0, min(in_features * out_features,
                            round(in_features * out_features * connectivity_density)))
    # Spread selected edges across the full matrix instead of filling the
    # first rows. A CPU generator keeps the topology deterministic across
    # CPU/CUDA/MPS runs; only the final Boolean mask is moved to the target.
    mask_seed = 20261221 + in_features * 1009 + out_features * 9176
    generator = torch.Generator(device="cpu").manual_seed(mask_seed)
    selected_edges = torch.randperm(
        in_features * out_features, generator=generator
    )[:edge_count].to(device=device)
    connectivity_mask = torch.zeros(
        (out_features, in_features), device=device, dtype=torch.bool
    )
    connectivity_mask.reshape(-1)[selected_edges] = True
    runtime = _make_runtime(plastic_projection, connectivity_mask)
    pre = _activity(in_features, density, device=device)
    x = pre

    with torch.no_grad():
        reference_output = baseline(x)
        initial_output = plastic_projection(x)
    _sync(device)
    initial_error = float((reference_output - initial_output).abs().max().item())

    baseline_times: list[float] = []
    plastic_times: list[float] = []
    # Initialize every configured stream before collecting measurements. This
    # keeps per-stream memory accounting valid even when warmup + runs is
    # smaller than the requested stream count.
    effective_warmup = max(warmup, stream_count)
    stream_states = {}
    with torch.no_grad():
        for step in range(effective_warmup + runs):
            stream_id = f"stream-{step % stream_count}"
            start = time.perf_counter()
            _ = baseline(x)
            _sync(device)
            base_ms = (time.perf_counter() - start) * 1000.0

            start = time.perf_counter()
            projected = plastic_projection(x)
            report = runtime.observe(
                SensorModality.SCREEN, stream_id, pre, projected,
                dt_ms=10.0, modulator=0.5,
            )
            stream_states[stream_id] = report.state
            _sync(device)
            plastic_ms = (time.perf_counter() - start) * 1000.0
            if step >= effective_warmup:
                baseline_times.append(base_ms)
                plastic_times.append(plastic_ms)

    state_bytes = _tensor_bytes(stream_states)
    delta = plastic_projection.weight - baseline.weight
    return {
        "in_features": in_features,
        "out_features": out_features,
        "synapses": in_features * out_features,
        "plastic_synapses": edge_count,
        "connectivity_density": connectivity_density,
        "out_degree_min": int(connectivity_mask.sum(dim=1).min().item()),
        "out_degree_max": int(connectivity_mask.sum(dim=1).max().item()),
        "in_degree_min": int(connectivity_mask.sum(dim=0).min().item()),
        "in_degree_max": int(connectivity_mask.sum(dim=0).max().item()),
        "input_activity": density,
        "output_activity": float((initial_output.abs() >= float(runtime.encoder.threshold)).float().mean().item()),
        "streams_configured": stream_count,
        "streams_initialized": len(stream_states),
        "baseline_forward_ms": {
            "median": statistics.median(baseline_times),
            "p95": _percentile(baseline_times, 0.95),
        },
        "forward_plus_local_plasticity_ms": {
            "median": statistics.median(plastic_times),
            "p95": _percentile(plastic_times, 0.95),
        },
        "incremental_plasticity_ms": {
            "median": max(0.0, statistics.median(plastic_times) - statistics.median(baseline_times)),
        },
        "slowdown_ratio": statistics.median(plastic_times) / max(statistics.median(baseline_times), 1e-12),
        "plasticity_state_tensor_bytes": state_bytes,
        "max_abs_weight_delta": float(delta.abs().max().item()),
        "changed_weight_count": int(torch.count_nonzero(delta).item()),
        "initial_forward_max_abs_error": initial_error,
    }


def run_benchmark(*, device_name: str = "cpu", warmup: int = 2,
                  runs: int = 7, quick: bool = False) -> dict[str, Any]:
    if warmup < 0 or runs < 1:
        raise ValueError("warmup must be non-negative and runs must be positive")
    device = torch.device(device_name)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is unavailable")
    if device.type == "mps" and not torch.backends.mps.is_available():
        raise RuntimeError("MPS was requested but is unavailable")
    if quick:
        dimensions, densities, connectivity_densities, stream_counts = (
            [(16, 24)], [0.05, 0.5], [0.25, 1.0], [1, 2]
        )
    else:
        dimensions = [(64, 128), (256, 256), (512, 512)]
        densities, connectivity_densities, stream_counts = (
            [0.01, 0.05, 0.2, 1.0], [0.1, 0.25, 0.5, 1.0], [1, 8]
        )
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    cases = [
        _measure_case(
            in_features=din, out_features=dout, density=density,
            connectivity_density=connectivity_density,
            stream_count=streams, warmup=warmup, runs=runs, device=device,
        )
        for din, dout in dimensions
        for density in densities
        for connectivity_density in connectivity_densities
        for streams in stream_counts
    ]
    return {
        "benchmark": "sensory_projection_local_plasticity",
        "schema_version": 1,
        "device": str(device),
        "torch_version": torch.__version__,
        "python_version": platform.python_version(),
        "warmup": warmup,
        "runs": runs,
        "quick": quick,
        "method": {
            "baseline": "nn.Linear forward only",
            "plasticity": "same nn.Linear forward plus SensoryProjectionPlasticityRuntime.observe on a fixed anatomical edge mask",
            "connectivity": "seeded uniform random edge masks at exact requested density, distributed across the full projection matrix; nn.Linear inference remains dense",
            "stream_policy": "round-robin independent stream IDs; shared projection weights",
            "activity": "deterministic thresholded vectors at requested density",
            "memory": "unique tensor payload bytes in initialized per-stream state; excludes Python/container overhead",
            "timing": "wall-clock milliseconds; CUDA/MPS synchronized around measured regions",
        },
        "cuda_peak_allocated_bytes": (
            torch.cuda.max_memory_allocated(device) if device.type == "cuda" else None
        ),
        "cases": cases,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cpu", choices=("cpu", "cuda", "mps"))
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--runs", type=int, default=7)
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    report = run_benchmark(
        device_name=args.device, warmup=args.warmup, runs=args.runs, quick=args.quick,
    )
    rendered = json.dumps(report, indent=2, sort_keys=True)
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered + "\n", encoding="utf-8")
    print(rendered)


if __name__ == "__main__":
    main()
