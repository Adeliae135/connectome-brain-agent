"""Repeated-process stability benchmark for sensory projection execution paths.

Each repetition runs in a fresh Python process. Cases are shuffled independently
between processes to reduce systematic order/thermal bias. This is an evaluation
harness only; it does not select or alter production execution backends.
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import statistics
import subprocess
import sys
from pathlib import Path
from typing import Any

import torch

from evaluation.sparse_sensory_projection_forward_benchmark import (
    FULL_DIMENSIONS,
    _run_case,
)


def _percentile(values: list[float], fraction: float) -> float:
    ordered = sorted(values)
    if not ordered:
        return 0.0
    index = min(len(ordered) - 1, max(0, round((len(ordered) - 1) * fraction)))
    return ordered[index]


def _mad(values: list[float]) -> float:
    if not values:
        return 0.0
    center = statistics.median(values)
    return statistics.median(abs(value - center) for value in values)


def _host_metadata() -> dict[str, Any]:
    return {
        "system": platform.system(),
        "release": platform.release(),
        "machine": platform.machine(),
        "processor": platform.processor() or None,
        "python_version": platform.python_version(),
        "torch_version": torch.__version__,
        "logical_cpu_count": os.cpu_count(),
        "torch_num_threads": torch.get_num_threads(),
        "torch_num_interop_threads": torch.get_num_interop_threads(),
        "cpu_affinity_or_thermal_metadata": "not collected by this portable harness",
    }


def _worker(
    *,
    device_name: str,
    warmup: int,
    runs: int,
    order_seed: int,
    quick: bool,
) -> dict[str, Any]:
    import random

    device = torch.device(device_name)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is unavailable")
    if device.type == "mps" and not torch.backends.mps.is_available():
        raise RuntimeError("MPS was requested but is unavailable")

    if quick:
        dimensions = [(64, 128)]
        densities = [0.1, 0.5]
        activities = [0.01, 0.2]
    else:
        dimensions = list(FULL_DIMENSIONS)
        densities = [0.1, 0.25, 0.5, 1.0]
        activities = [0.01, 0.05, 0.2, 1.0]

    schedule = [
        (din, dout, density, activity)
        for din, dout in dimensions
        for density in densities
        for activity in activities
    ]
    random.Random(order_seed).shuffle(schedule)

    cases = []
    for din, dout, density, activity in schedule:
        case_seed = (
            20261221 + din * 31 + dout * 17
            + round(density * 1000) + round(activity * 10000)
        )
        cases.append(_run_case(
            in_features=din,
            out_features=dout,
            connectivity_density=density,
            input_activity=activity,
            warmup=warmup,
            runs=runs,
            device=device,
            seed=case_seed,
        ))

    return {
        "order_seed": order_seed,
        "device": str(device),
        "host": _host_metadata(),
        "warmup": warmup,
        "runs_per_case": runs,
        "cases": cases,
    }


def _case_key(case: dict[str, Any]) -> tuple[int, int, float, float]:
    return (
        int(case["in_features"]),
        int(case["out_features"]),
        float(case["connectivity_density_requested"]),
        float(case["input_activity_requested"]),
    )


def _summarize_method(samples: list[float]) -> dict[str, float | int]:
    return {
        "process_repetitions": len(samples),
        "median_of_process_medians_ms": statistics.median(samples),
        "mad_ms": _mad(samples),
        "p95_ms": _percentile(samples, 0.95),
        "min_ms": min(samples),
        "max_ms": max(samples),
    }


def summarize_repetitions(reports: list[dict[str, Any]]) -> dict[str, Any]:
    if not reports:
        raise ValueError("at least one worker report is required")
    device_names = {report["device"] for report in reports}
    if len(device_names) != 1:
        raise ValueError("all repetitions must use the same device")

    indexed: dict[tuple[int, int, float, float], list[dict[str, Any]]] = {}
    for report in reports:
        for case in report["cases"]:
            indexed.setdefault(_case_key(case), []).append(case)

    summaries = []
    for key in sorted(indexed):
        cases = indexed[key]
        if len(cases) != len(reports):
            raise ValueError(f"case {key} is missing from one or more repetitions")

        methods: dict[str, Any] = {}
        for method_name in ("dense", "csr", "active_feature_gather"):
            timings = []
            for case in cases:
                method = case[method_name]
                if method_name == "csr" and method["status"] != "available":
                    continue
                timings.append(float(method["timing"]["median_ms"]))
            methods[method_name] = (
                _summarize_method(timings) if timings else {"status": "unsupported"}
            )

        summaries.append({
            "in_features": key[0],
            "out_features": key[1],
            "connectivity_density": key[2],
            "input_activity": key[3],
            "methods": methods,
        })

    return {
        "benchmark": "repeated_sparse_sensory_projection_forward",
        "schema_version": 1,
        "device": next(iter(device_names)),
        "host": reports[0]["host"],
        "process_repetitions": len(reports),
        "worker_order_seeds": [report["order_seed"] for report in reports],
        "warmup_per_case": reports[0]["warmup"],
        "timed_iterations_per_case": reports[0]["runs_per_case"],
        "case_order": "independently shuffled per process",
        "summary_definition": (
            "MAD and percentiles are computed across per-process timing medians; "
            "raw per-process reports are retained below."
        ),
        "cases": summaries,
        "raw_process_reports": reports,
    }


def run_repeated_benchmark(
    *,
    device_name: str = "cpu",
    repetitions: int = 5,
    warmup: int = 3,
    runs: int = 15,
    quick: bool = False,
    order_seed: int = 20261221,
    threads: int | None = None,
) -> dict[str, Any]:
    if repetitions < 1 or warmup < 0 or runs < 1:
        raise ValueError("repetitions/runs must be positive and warmup non-negative")
    if threads is not None and threads < 1:
        raise ValueError("threads must be positive when provided")

    script_path = str(Path(__file__).resolve())
    reports = []
    env = os.environ.copy()
    if threads is not None:
        env["OMP_NUM_THREADS"] = str(threads)
        env["MKL_NUM_THREADS"] = str(threads)
        env["OPENBLAS_NUM_THREADS"] = str(threads)

    for repetition in range(repetitions):
        seed = order_seed + repetition * 104729
        command = [
            sys.executable, script_path, "--worker",
            "--device", device_name,
            "--warmup", str(warmup),
            "--runs", str(runs),
            "--order-seed", str(seed),
        ]
        if quick:
            command.append("--quick")
        completed = subprocess.run(
            command, check=True, capture_output=True, text=True, env=env
        )
        reports.append(json.loads(completed.stdout))

    result = summarize_repetitions(reports)
    result["requested_threads"] = threads
    result["quick"] = quick
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cpu", choices=("cpu", "cuda", "mps"))
    parser.add_argument("--repetitions", type=int, default=5)
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--runs", type=int, default=15)
    parser.add_argument("--threads", type=int)
    parser.add_argument("--order-seed", type=int, default=20261221)
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()

    if args.worker:
        result = _worker(
            device_name=args.device,
            warmup=args.warmup,
            runs=args.runs,
            order_seed=args.order_seed,
            quick=args.quick,
        )
    else:
        result = run_repeated_benchmark(
            device_name=args.device,
            repetitions=args.repetitions,
            warmup=args.warmup,
            runs=args.runs,
            quick=args.quick,
            order_seed=args.order_seed,
            threads=args.threads,
        )
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
