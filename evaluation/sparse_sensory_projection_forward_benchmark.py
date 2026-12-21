"""Matched dense/CSR/event-feature sensory projection forward benchmark.

This is an evaluation harness, not a production backend selector. It compares
three mathematically equivalent paths for a batch of one:
1. Dense masked matrix multiplication.
2. Static anatomical sparse weights in CSR format.
3. Dynamic active-input feature gathering followed by a reduced dense matmul.

Sparse topology construction is setup cost and excluded from per-step latency;
active-feature discovery and weight gathering are included because they occur
on each forward pass. Outputs are checked against the dense reference.
"""
from __future__ import annotations

import argparse
import json
import platform
import statistics
import time
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F


# Include the repository's default 256-dimensional sensory projection path.
FULL_DIMENSIONS = ((128, 256), (256, 256), (512, 512), (1024, 1024))


def _sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elif device.type == "mps":
        torch.mps.synchronize()


def _percentile(values: list[float], fraction: float) -> float:
    ordered = sorted(values)
    if not ordered:
        return 0.0
    index = min(len(ordered) - 1, max(0, round((len(ordered) - 1) * fraction)))
    return ordered[index]


def _make_case(
    in_features: int,
    out_features: int,
    connectivity_density: float,
    input_activity: float,
    *,
    device: torch.device,
    seed: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    if not 0.0 < connectivity_density <= 1.0:
        raise ValueError("connectivity_density must be in (0, 1]")
    if not 0.0 < input_activity <= 1.0:
        raise ValueError("input_activity must be in (0, 1]")
    generator = torch.Generator(device="cpu").manual_seed(seed)
    total = in_features * out_features
    edge_count = max(1, min(total, round(total * connectivity_density)))
    selected = torch.randperm(total, generator=generator)[:edge_count].to(device)
    mask = torch.zeros(total, dtype=torch.bool, device=device)
    mask[selected] = True
    dense_weight = torch.randn(
        (out_features, in_features), generator=generator, dtype=torch.float32
    ).to(device)
    dense_weight = dense_weight * mask.reshape(out_features, in_features)
    bias = torch.randn((out_features,), generator=generator, dtype=torch.float32).to(device)

    active_count = max(1, min(in_features, round(in_features * input_activity)))
    active_indices = torch.randperm(in_features, generator=generator)[:active_count].to(device)
    x = torch.zeros((1, in_features), device=device, dtype=torch.float32)
    values = torch.randn((1, active_count), generator=generator, dtype=torch.float32).to(device)
    x[:, active_indices] = values
    return x, dense_weight, bias, mask.reshape(out_features, in_features)


def dense_projection(x: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor) -> torch.Tensor:
    return F.linear(x, weight, bias)


def csr_projection(
    x: torch.Tensor, sparse_weight: torch.Tensor, bias: torch.Tensor
) -> torch.Tensor:
    if sparse_weight.layout != torch.sparse_csr:
        raise TypeError("sparse_weight must use CSR layout")
    return torch.sparse.mm(sparse_weight, x.transpose(0, 1)).transpose(0, 1) + bias


def active_feature_projection(
    x: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor
) -> torch.Tensor:
    """Gather active presynaptic features and their columns on every call."""
    if x.ndim != 2 or x.shape[0] != 1:
        raise ValueError("active-feature benchmark currently requires batch size 1")
    active_indices = torch.nonzero(x[0] != 0, as_tuple=False).flatten()
    active_input = x.index_select(1, active_indices)
    active_weight = weight.index_select(1, active_indices)
    return F.linear(active_input, active_weight, bias)


def _measure(
    fn,
    *,
    device: torch.device,
    warmup: int,
    runs: int,
) -> dict[str, float]:
    for _ in range(warmup):
        _ = fn()
    _sync(device)
    samples = []
    for _ in range(runs):
        _sync(device)
        start = time.perf_counter()
        _ = fn()
        _sync(device)
        samples.append((time.perf_counter() - start) * 1000.0)
    return {
        "median_ms": statistics.median(samples),
        "p95_ms": _percentile(samples, 0.95),
        "min_ms": min(samples),
    }


def _csr_storage_bytes(value: torch.Tensor) -> int:
    if value.layout != torch.sparse_csr:
        return 0
    return (
        value.crow_indices().numel() * value.crow_indices().element_size()
        + value.col_indices().numel() * value.col_indices().element_size()
        + value.values().numel() * value.values().element_size()
    )


def _run_case(
    *,
    in_features: int,
    out_features: int,
    connectivity_density: float,
    input_activity: float,
    warmup: int,
    runs: int,
    device: torch.device,
    seed: int,
) -> dict[str, Any]:
    x, weight, bias, mask = _make_case(
        in_features, out_features, connectivity_density, input_activity,
        device=device, seed=seed,
    )
    dense = lambda: dense_projection(x, weight, bias)
    active = lambda: active_feature_projection(x, weight, bias)
    reference = dense()
    active_output = active()
    _sync(device)
    active_error = float((reference - active_output).abs().max().item())

    csr_report: dict[str, Any]
    csr_weight = None
    try:
        csr_weight = weight.to_sparse_csr()
        sparse_output = csr_projection(x, csr_weight, bias)
        _sync(device)
        csr_error = float((reference - sparse_output).abs().max().item())
        csr_report = {
            "status": "available",
            "max_abs_error": csr_error,
            "storage_bytes": _csr_storage_bytes(csr_weight),
            "nnz": int(csr_weight.values().numel()),
            "timing": _measure(
                lambda: csr_projection(x, csr_weight, bias),
                device=device, warmup=warmup, runs=runs,
            ),
        }
    except (RuntimeError, NotImplementedError) as exc:
        csr_report = {
            "status": "unsupported",
            "reason": str(exc).splitlines()[0][:300],
            "max_abs_error": None,
            "storage_bytes": None,
            "nnz": None,
            "timing": None,
        }

    dense_timing = _measure(dense, device=device, warmup=warmup, runs=runs)
    active_timing = _measure(active, device=device, warmup=warmup, runs=runs)
    dense_bytes = weight.numel() * weight.element_size()
    return {
        "in_features": in_features,
        "out_features": out_features,
        "total_synapses": in_features * out_features,
        "anatomical_synapses": int(mask.sum().item()),
        "connectivity_density_requested": connectivity_density,
        "connectivity_density_actual": float(mask.float().mean().item()),
        "input_active_features": int(torch.count_nonzero(x).item()),
        "input_activity_requested": input_activity,
        "dense_weight_storage_bytes": dense_bytes,
        "dense": {
            "timing": dense_timing,
            "max_abs_error": 0.0,
        },
        "csr": csr_report,
        "active_feature_gather": {
            "timing": active_timing,
            "max_abs_error": active_error,
            "per_step_gathers_active_weight_columns": True,
        },
        "active_feature_speedup_vs_dense": (
            dense_timing["median_ms"] / max(active_timing["median_ms"], 1e-12)
        ),
        "csr_speedup_vs_dense": (
            dense_timing["median_ms"] / max(csr_report["timing"]["median_ms"], 1e-12)
            if csr_report["status"] == "available" else None
        ),
    }


def run_benchmark(
    *,
    device_name: str = "cpu",
    warmup: int = 2,
    runs: int = 5,
    quick: bool = False,
) -> dict[str, Any]:
    if warmup < 0 or runs < 1:
        raise ValueError("warmup must be non-negative and runs must be positive")
    device = torch.device(device_name)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is unavailable")
    if device.type == "mps" and not torch.backends.mps.is_available():
        raise RuntimeError("MPS was requested but is unavailable")
    if quick:
        dimensions = [(64, 128)]
        connectivity_densities = [0.1, 0.5]
        input_activities = [0.01, 0.2]
    else:
        dimensions = list(FULL_DIMENSIONS)
        connectivity_densities = [0.1, 0.25, 0.5, 1.0]
        input_activities = [0.01, 0.05, 0.2, 1.0]

    cases = []
    for din, dout in dimensions:
        for density in connectivity_densities:
            for activity in input_activities:
                cases.append(_run_case(
                    in_features=din,
                    out_features=dout,
                    connectivity_density=density,
                    input_activity=activity,
                    warmup=warmup,
                    runs=runs,
                    device=device,
                    seed=20261221 + din * 31 + dout * 17
                    + round(density * 1000) + round(activity * 10000),
                ))
    return {
        "benchmark": "sparse_sensory_projection_forward",
        "schema_version": 1,
        "device": str(device),
        "torch_version": torch.__version__,
        "python_version": platform.python_version(),
        "warmup": warmup,
        "runs": runs,
        "quick": quick,
        "methods": {
            "dense": "F.linear over dense weight matrix with anatomical zeros",
            "csr": "torch.sparse.mm with static CSR anatomical weights",
            "active_feature_gather": (
                "find nonzero input features, gather corresponding weight columns, "
                "then F.linear; index discovery and gathers are timed"
            ),
            "fairness": (
                "all methods use identical masked weights, input, and bias; "
                "topology conversion is setup and excluded from per-step timing"
            ),
            "representative_default_projection": "256x256 (default 256-dim vision/audio embedding to 256-wide channel)",
            "limitations": (
                "batch size one; no plasticity updates; synthetic projection; "
                "hardware-specific results are required before backend selection"
            ),
        },
        "cases": cases,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cpu", choices=("cpu", "cuda", "mps"))
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--runs", type=int, default=5)
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    report = run_benchmark(
        device_name=args.device,
        warmup=args.warmup,
        runs=args.runs,
        quick=args.quick,
    )
    rendered = json.dumps(report, indent=2, sort_keys=True)
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered + "\n", encoding="utf-8")
    print(rendered)


if __name__ == "__main__":
    main()
