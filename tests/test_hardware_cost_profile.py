import pytest

from evaluation.hardware_cost_profile import (
    CalibrationError,
    HardwareCostProfile,
    ResolutionTier,
    TierBenchmarkSample,
)


def sample(tier, seconds, *, units=100, backend="torch", device="cpu", workload="same"):
    return TierBenchmarkSample(
        tier=tier, backend=backend, device=device, workload_id=workload,
        work_units=units, median_seconds=seconds, measured_runs=5,
        peak_memory_bytes=1024,
    )


def complete_samples():
    return [
        sample(ResolutionTier.MACRO, 0.01),
        sample(ResolutionTier.MESO, 0.04),
        sample(ResolutionTier.MICRO, 0.16),
    ]


def test_profile_uses_measured_median_rate_and_builds_scheduler_costs():
    profile = HardwareCostProfile.from_samples(complete_samples())
    assert profile.backend == "torch"
    assert profile.device == "cpu"
    assert profile.is_monotonic
    assert profile.measured_cost_order == (
        ResolutionTier.MACRO, ResolutionTier.MESO, ResolutionTier.MICRO
    )
    assert profile.estimate_seconds(ResolutionTier.MESO, 200) == pytest.approx(0.08)
    assert profile.scheduler_costs(100) == {
        "macro_cost": pytest.approx(0.01),
        "meso_cost": pytest.approx(0.04),
        "micro_cost": pytest.approx(0.16),
    }


def test_profile_aggregates_repeated_samples_by_median_rate():
    samples = complete_samples() + [
        sample(ResolutionTier.MACRO, 0.012),
        sample(ResolutionTier.MESO, 0.038),
        sample(ResolutionTier.MICRO, 0.17),
    ]
    profile = HardwareCostProfile.from_samples(samples)
    assert profile.costs[ResolutionTier.MACRO].seconds_per_work_unit == pytest.approx(0.00011)
    assert profile.costs[ResolutionTier.MESO].sample_count == 2
    assert profile.costs[ResolutionTier.MICRO].peak_memory_bytes == 1024


def test_profile_rejects_missing_tier():
    with pytest.raises(CalibrationError, match="missing tier"):
        HardwareCostProfile.from_samples(complete_samples()[:2])


def test_profile_rejects_mixed_backend_device_or_workload():
    samples = complete_samples()
    samples[-1] = sample(ResolutionTier.MICRO, 0.16, device="cuda")
    with pytest.raises(CalibrationError, match="share backend"):
        HardwareCostProfile.from_samples(samples)


def test_profile_preserves_non_monotonic_measurements_without_smoothing():
    samples = [
        sample(ResolutionTier.MACRO, 0.10),
        sample(ResolutionTier.MESO, 0.20),
        sample(ResolutionTier.MICRO, 0.15),
    ]
    profile = HardwareCostProfile.from_samples(samples)
    assert not profile.is_monotonic
    assert profile.measured_cost_order == (
        ResolutionTier.MACRO, ResolutionTier.MICRO, ResolutionTier.MESO
    )
    assert profile.costs[ResolutionTier.MESO].seconds_per_work_unit == pytest.approx(0.002)
    assert profile.scheduler_costs(100) == {
        "macro_cost": pytest.approx(0.10),
        "meso_cost": pytest.approx(0.20),
        "micro_cost": pytest.approx(0.15),
    }


@pytest.mark.parametrize("seconds", [0, -1, float("nan"), float("inf")])
def test_sample_rejects_invalid_duration(seconds):
    with pytest.raises(CalibrationError):
        sample(ResolutionTier.MACRO, seconds)


def test_estimator_rejects_invalid_work_units():
    profile = HardwareCostProfile.from_samples(complete_samples())
    with pytest.raises(ValueError):
        profile.estimate_seconds(ResolutionTier.MACRO, 0)
