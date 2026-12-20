import math

import pytest

from evaluation.evolution_profiler import (
    ProfilingError,
    load_matched_neural_step_report,
    profile_callable,
)


def _report():
    config = {
        "batch_size": 2, "n_pre": 8, "n_post": 16, "edge_count": 32,
        "steps": 4, "dt_ms": 0.5, "dtype": "torch.float32",
    }
    environment = {"device": "cpu", "python": "3.x"}
    equivalence = {"equivalent": True, "spike_mismatches": 0}
    results = []
    for ratio, dense_time, sparse_time in ((0.0, 0.010, 0.002), (0.5, 0.010, 0.020)):
        results.extend((
            {
                "name": f"matched_dense_neural_step[active_ratio={ratio:.3f}]",
                "active_ratio": ratio, "median_seconds": dense_time,
                "equivalence": equivalence, "counters": {"steps": 4},
            },
            {
                "name": f"matched_sparse_neural_step[active_ratio={ratio:.3f}]",
                "active_ratio": ratio, "median_seconds": sparse_time,
                "equivalence": equivalence, "counters": {"steps": 4},
            },
        ))
    return {
        "benchmark_kind": "matched_dense_sparse_projection_conductance_lif",
        "configuration": config,
        "environment": environment,
        "results": results,
    }


def test_profile_callable_records_reproducible_cost_metadata():
    result = profile_callable(
        lambda: {"events_processed": 12},
        benchmark_id="tiny-test",
        configuration={"size": 12},
        warmup_runs=1,
        measured_runs=3,
        operation_count_per_run=48,
    )
    assert result.measured_runs == 3
    assert result.warmup_runs == 1
    assert result.median_latency_ms >= 0
    assert result.operation_count_per_run == 48
    assert result.counters == {"events_processed": 12}
    assert len(result.environment_fingerprint) == 64
    assert result.python_peak_allocated_bytes is not None


def test_profile_callable_validates_repetitions_and_device():
    with pytest.raises(ProfilingError):
        profile_callable(lambda: None, benchmark_id="x", configuration={}, measured_runs=0)
    with pytest.raises(ProfilingError):
        profile_callable(
            lambda: None, benchmark_id="x", configuration={},
            operation_count_per_run=-1,
        )
    with pytest.raises(ProfilingError):
        profile_callable(lambda: None, benchmark_id="x", configuration={}, device="cuda")


def test_parse_matched_benchmark_and_preserve_crossover_observations():
    observations = load_matched_neural_step_report(_report())
    assert len(observations) == 2
    assert observations[0].active_ratio == 0.0
    assert observations[0].sparse_to_dense_ratio == pytest.approx(0.2)
    assert observations[1].sparse_to_dense_ratio == pytest.approx(2.0)
    assert observations[0].equivalent is True


def test_reject_wrong_benchmark_kind_and_incomplete_pair():
    report = _report()
    report["benchmark_kind"] = "other"
    with pytest.raises(ProfilingError, match="benchmark_kind"):
        load_matched_neural_step_report(report)

    report = _report()
    report["results"].pop()
    with pytest.raises(ProfilingError, match="incomplete"):
        load_matched_neural_step_report(report)


def test_reject_non_equivalent_or_invalid_timing():
    report = _report()
    report["results"][0]["equivalence"] = {"equivalent": False}
    with pytest.raises(ProfilingError, match="not equivalent"):
        load_matched_neural_step_report(report)

    report = _report()
    report["results"][0]["median_seconds"] = math.nan
    with pytest.raises(ProfilingError, match="finite and positive"):
        load_matched_neural_step_report(report)


def test_reject_incomplete_workload_identity():
    report = _report()
    del report["configuration"]["n_post"]
    with pytest.raises(ProfilingError, match="configuration"):
        load_matched_neural_step_report(report)
