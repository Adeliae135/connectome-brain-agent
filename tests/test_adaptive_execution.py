from __future__ import annotations

import pytest

from core.adaptive_execution import (
    AdaptiveExecutionController,
    AdaptiveExecutionState,
    ExecutionCostPoint,
    ExecutionCostProfile,
    ExecutionMode,
)


def profile() -> ExecutionCostProfile:
    return ExecutionCostProfile(
        calibration_id="cpu-test-v1",
        backend="cpu",
        device="cpu",
        feature_count=100,
        batch_size=1,
        edge_count=800,
        dtype="torch.float32",
        source_commit="test-commit",
        points=(
            ExecutionCostPoint(0.0, 100.0, 40.0),
            ExecutionCostPoint(0.05, 100.0, 80.0),
            ExecutionCostPoint(0.10, 100.0, 120.0),
            ExecutionCostPoint(1.0, 100.0, 200.0),
        ),
    )


def test_profile_interpolates_measured_costs_and_selects_cheaper_mode():
    measured = profile()
    assert measured.estimate_us(ExecutionMode.DENSE, 0.075) == pytest.approx(100.0)
    assert measured.estimate_us(ExecutionMode.SPARSE, 0.075) == pytest.approx(100.0)

    controller = AdaptiveExecutionController(measured, minimum_relative_gain=0.0)
    sparse, state = controller.select(2, 100, step_index=0)
    dense, _ = controller.select(80, 100, step_index=1)

    assert sparse.mode is ExecutionMode.SPARSE
    assert sparse.estimated_sparse_us < sparse.estimated_dense_us
    assert dense.mode is ExecutionMode.DENSE
    assert dense.estimated_dense_us < dense.estimated_sparse_us
    assert state.calibration_id == measured.calibration_id


def test_hysteresis_prevents_rapid_switching_near_mode_changes():
    controller = AdaptiveExecutionController(
        profile(), minimum_relative_gain=0.05, minimum_dwell_steps=2
    )
    first, state = controller.select(2, 100, step_index=0)
    assert first.mode is ExecutionMode.SPARSE

    held, state = controller.select(80, 100, step_index=1, state=state)
    assert held.mode is ExecutionMode.SPARSE
    assert not held.switched

    changed, state = controller.select(80, 100, step_index=2, state=state)
    assert changed.mode is ExecutionMode.DENSE
    assert changed.switched

    held_again, state = controller.select(2, 100, step_index=3, state=state)
    assert held_again.mode is ExecutionMode.DENSE
    assert not held_again.switched

    changed_again, _ = controller.select(2, 100, step_index=4, state=state)
    assert changed_again.mode is ExecutionMode.SPARSE
    assert changed_again.switched


def test_profile_can_be_built_from_paired_benchmark_report():
    report = {
        "environment": {
            "device_type": "cpu",
            "device": "cpu",
            "github_sha": "abc123",
        },
        "configuration": {
            "feature_count": 100,
            "batch_size": 1,
            "sensory_edge_count": 800,
            "dtype": "torch.float32",
        },
        "results": [
            {
                "name": "dense_projection_pipeline[active_ratio=0.000]",
                "active_ratio": 0.0,
                "median_seconds": 100e-6,
            },
            {
                "name": "sparse_extraction_plus_projection[active_ratio=0.000]",
                "active_ratio": 0.0,
                "median_seconds": 40e-6,
            },
            {
                "name": "dense_projection_pipeline[active_ratio=1.000]",
                "active_ratio": 1.0,
                "median_seconds": 100e-6,
            },
            {
                "name": "sparse_extraction_plus_projection[active_ratio=1.000]",
                "active_ratio": 1.0,
                "median_seconds": 200e-6,
            },
        ],
    }
    measured = ExecutionCostProfile.from_benchmark_report(
        report, calibration_id="report-v1"
    )
    assert measured.backend == "cpu"
    assert measured.source_commit == "abc123"
    assert measured.estimate_us(ExecutionMode.SPARSE, 0.0) == pytest.approx(40.0)
    assert measured.estimate_us(ExecutionMode.SPARSE, 1.0) == pytest.approx(200.0)


def test_rejects_incompatible_state_and_non_monotonic_steps():
    controller = AdaptiveExecutionController(profile())
    _, state = controller.select(1, 100, step_index=0)
    with pytest.raises(ValueError, match="strictly"):
        controller.select(1, 100, step_index=0, state=state)

    other = ExecutionCostProfile(
        calibration_id="different-v1",
        backend="cpu",
        device="cpu",
        feature_count=100,
        batch_size=1,
        edge_count=800,
        dtype="torch.float32",
        source_commit="test-commit",
        points=profile().points,
    )
    with pytest.raises(ValueError, match="different calibration"):
        AdaptiveExecutionController(other).select(1, 100, step_index=1, state=state)


def test_profile_requires_full_activity_range_and_valid_costs():
    with pytest.raises(ValueError, match="full"):
        ExecutionCostProfile(
            calibration_id="bad",
            backend="cpu",
            device="cpu",
            feature_count=10,
            batch_size=1,
            edge_count=10,
            dtype="float32",
            source_commit="test",
            points=(
                ExecutionCostPoint(0.1, 1.0, 2.0),
                ExecutionCostPoint(1.0, 1.0, 2.0),
            ),
        )
    with pytest.raises(ValueError, match="positive"):
        ExecutionCostPoint(0.0, 0.0, 1.0)


def test_rejects_input_population_that_does_not_match_calibration():
    controller = AdaptiveExecutionController(profile())
    with pytest.raises(ValueError, match="calibrated"):
        controller.select(1, 99, step_index=0)


def matched_report():
    ratios = (0.0, 0.01, 0.05, 0.10, 0.20, 0.50, 1.0)
    results = []
    for ratio in ratios:
        equivalence = {"equivalent": True}
        results.extend((
            {"name": f"matched_dense_neural_step[active_ratio={ratio:.3f}]", "active_ratio": ratio,
             "median_seconds": 0.018 + ratio * 0.001, "equivalence": equivalence},
            {"name": f"matched_sparse_neural_step[active_ratio={ratio:.3f}]", "active_ratio": ratio,
             "median_seconds": 0.002 + ratio * 0.08, "equivalence": equivalence},
        ))
    return {
        "benchmark_kind": "matched_dense_sparse_projection_conductance_lif",
        "environment": {"device_type": "cpu", "device": "cpu", "github_sha": "matched-sha"},
        "configuration": {
            "batch_size": 2, "n_pre": 512, "n_post": 1024, "edge_count": 16384,
            "steps": 32, "dt_ms": 0.5, "conductance_cutoff_nS": 0.001,
            "dtype": "torch.float32",
        },
        "results": results,
    }


def test_profile_builds_from_matched_neural_step_report_and_binds_workload():
    measured = ExecutionCostProfile.from_matched_neural_step_report(
        matched_report(), calibration_id="matched-cpu-v1"
    )
    assert measured.benchmark_kind == "matched_dense_sparse_projection_conductance_lif"
    assert (measured.feature_count, measured.post_count, measured.edge_count) == (512, 1024, 16384)
    assert measured.simulation_steps == 32
    assert measured.dt_ms == pytest.approx(0.5)
    assert measured.conductance_cutoff_nS == pytest.approx(0.001)
    controller = AdaptiveExecutionController(measured)
    decision, _ = controller.select(
        0, 1024, step_index=0, post_count=1024, simulation_steps=32,
        dt_ms=0.5, conductance_cutoff_nS=0.001,
        pre_count=512, batch_size=2, edge_count=16384,
        dtype="torch.float32", backend="cpu", device="cpu",
    )
    assert decision.mode is ExecutionMode.SPARSE


def test_matched_profile_rejects_missing_workload_identity_and_mismatch():
    measured = ExecutionCostProfile.from_matched_neural_step_report(
        matched_report(), calibration_id="matched-cpu-v1"
    )
    controller = AdaptiveExecutionController(measured)
    with pytest.raises(ValueError, match="requires post_count"):
        controller.select(0, 1024, step_index=0)
    with pytest.raises(ValueError, match="does not match"):
        controller.select(
            0, 1024, step_index=0, post_count=2048, simulation_steps=32,
            dt_ms=0.5, conductance_cutoff_nS=0.001,
            pre_count=512, batch_size=2, edge_count=16384,
            dtype="torch.float32", backend="cpu", device="cpu",
        )
    with pytest.raises(ValueError, match="does not match"):
        controller.select(
            0, 1024, step_index=0, post_count=1024, simulation_steps=64,
            dt_ms=0.5, conductance_cutoff_nS=0.001,
            pre_count=512, batch_size=2, edge_count=16384,
            dtype="torch.float32", backend="cpu", device="cpu",
        )


def test_matched_profile_rejects_unpaired_or_non_equivalent_measurements():
    report = matched_report()
    report["results"].pop()
    with pytest.raises(ValueError, match="unmatched"):
        ExecutionCostProfile.from_matched_neural_step_report(report, calibration_id="bad")
    report = matched_report()
    report["results"][0]["equivalence"] = {"equivalent": False}
    with pytest.raises(ValueError, match="equivalence"):
        ExecutionCostProfile.from_matched_neural_step_report(report, calibration_id="bad")


def test_matched_profile_rejects_wrong_benchmark_kind_and_incomplete_range():
    report = matched_report()
    report["benchmark_kind"] = "unrelated"
    with pytest.raises(ValueError, match="not a matched"):
        ExecutionCostProfile.from_matched_neural_step_report(report, calibration_id="bad")
    report = matched_report()
    report["results"] = [item for item in report["results"] if item["active_ratio"] != 0.0]
    with pytest.raises(ValueError, match="full"):
        ExecutionCostProfile.from_matched_neural_step_report(report, calibration_id="bad")
