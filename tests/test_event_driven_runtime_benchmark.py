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
    assert "dense_projection_pipeline[active_ratio=0.010]" in names
    assert "sparse_extraction_plus_projection[active_ratio=0.010]" in names
    assert "event_driven_conductance_lif[active_ratio=0.010]" in names
    assert "event_local_three_factor_plasticity[active_ratio=0.010]" in names
    assert "recurrent_predictive_conductance_circuit" in names
    assert all(result["median_seconds"] >= 0 for result in report["results"])
    assert all(isinstance(result["counters"], dict) for result in report["results"])

    recurrent = next(
        result for result in report["results"]
        if result["name"] == "recurrent_predictive_conductance_circuit"
    )
    counters = recurrent["counters"]
    # The first sample is mandatory warmup; identical follow-up samples should
    # be predicted and must not be routed through the expensive sensory path.
    assert counters["routed_feature_events"] < counters["dense_input_feature_steps"]
    assert counters["routed_feature_events"] == (
        report["configuration"]["batch_size"]
        * report["configuration"]["feature_count"]
    )
