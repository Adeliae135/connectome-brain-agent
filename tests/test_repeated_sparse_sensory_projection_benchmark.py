import pytest

from evaluation.repeated_sparse_sensory_projection_benchmark import (
    run_repeated_benchmark,
    summarize_repetitions,
)


def _report(order_seed, dense_ms, active_ms):
    return {
        "order_seed": order_seed,
        "device": "cpu",
        "host": {"system": "test"},
        "warmup": 0,
        "runs_per_case": 1,
        "cases": [{
            "in_features": 64,
            "out_features": 128,
            "connectivity_density_requested": 0.1,
            "input_activity_requested": 0.01,
            "dense": {"timing": {"median_ms": dense_ms}},
            "csr": {"status": "unsupported"},
            "active_feature_gather": {"timing": {"median_ms": active_ms}},
        }],
    }


def test_summary_reports_cross_process_median_and_mad():
    summary = summarize_repetitions([
        _report(1, 1.0, 2.0),
        _report(2, 2.0, 4.0),
        _report(3, 3.0, 6.0),
    ])
    methods = summary["cases"][0]["methods"]
    assert methods["dense"]["median_of_process_medians_ms"] == 2.0
    assert methods["dense"]["mad_ms"] == 1.0
    assert methods["active_feature_gather"]["median_of_process_medians_ms"] == 4.0
    assert methods["csr"]["status"] == "unsupported"


def test_summary_rejects_missing_or_mixed_device_reports():
    with pytest.raises(ValueError, match="at least one"):
        summarize_repetitions([])
    first = _report(1, 1.0, 2.0)
    second = _report(2, 1.0, 2.0)
    second["device"] = "mps"
    with pytest.raises(ValueError, match="same device"):
        summarize_repetitions([first, second])


def test_quick_repeated_benchmark_runs_in_independent_processes():
    result = run_repeated_benchmark(
        device_name="cpu",
        repetitions=2,
        warmup=0,
        runs=1,
        quick=True,
        threads=1,
    )
    assert result["process_repetitions"] == 2
    assert len(result["raw_process_reports"]) == 2
    assert len(result["cases"]) == 4
    assert result["case_order"] == "independently shuffled per process"
    assert result["host"]["logical_cpu_count"] is not None
