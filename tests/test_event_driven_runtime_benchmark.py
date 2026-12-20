from __future__ import annotations

import torch

from evaluation.event_driven_runtime_benchmark import run_benchmarks


def test_event_driven_runtime_benchmark_quick_cpu_smoke() -> None:
    report = run_benchmarks(
        device=torch.device("cpu"),
        warmup=0,
        runs=1,
        quick=True,
    )

    assert report["benchmark_kind"] == "event_driven_runtime_direct_execution"
    assert report["configuration"]["seed"] == 20261220
    names = {result["name"] for result in report["results"]}
    assert "dense_projection[active_ratio=0.010]" in names
    assert "active_event_projection[active_ratio=0.010]" in names
    assert "event_driven_conductance_lif[active_ratio=0.010]" in names
    assert "event_local_three_factor_plasticity[active_ratio=0.010]" in names
    assert "recurrent_predictive_conductance_circuit" in names
    assert all(result["median_seconds"] >= 0 for result in report["results"])
    assert all(isinstance(result["counters"], dict) for result in report["results"])
