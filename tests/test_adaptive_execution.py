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
