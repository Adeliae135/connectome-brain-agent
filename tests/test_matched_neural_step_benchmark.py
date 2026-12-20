from __future__ import annotations

import pytest
import torch

from evaluation.matched_neural_step_benchmark import run_benchmarks


def test_matched_neural_step_benchmark_quick_cpu_smoke() -> None:
    report = run_benchmarks(
        device=torch.device("cpu"),
        warmup=0,
        runs=1,
        quick=True,
    )

    assert report["benchmark_kind"] == "matched_dense_sparse_projection_conductance_lif"
    assert report["configuration"]["active_ratios"] == [0.0, 0.05, 0.20, 1.0]

    results = report["results"]
    assert len(results) == 8
    for result in results:
        assert result["median_seconds"] > 0
        assert result["equivalence"]["equivalent"] is True
        assert result["equivalence"]["spike_mismatches"] == 0

    names = {result["name"] for result in results}
    assert "matched_dense_neural_step[active_ratio=0.000]" in names
    assert "matched_sparse_neural_step[active_ratio=0.000]" in names
    assert "matched_dense_neural_step[active_ratio=1.000]" in names
    assert "matched_sparse_neural_step[active_ratio=1.000]" in names


def test_matched_neural_step_benchmark_rejects_invalid_run_count() -> None:
    with pytest.raises(ValueError, match="runs"):
        run_benchmarks(
            device=torch.device("cpu"),
            warmup=0,
            runs=0,
            quick=True,
        )
