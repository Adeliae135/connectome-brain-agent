import numpy as np
import pytest

from data.empirical.microns.functional_signal_qc import (
    analyze_signal_quality,
    robust_mad_scale,
)


def test_robust_mad_scale_is_zero_for_constant_values():
    assert robust_mad_scale(np.ones(20)) == 0.0


def test_qc_reports_drift_and_positive_excursion_metrics():
    dt = 0.1
    t = np.arange(1200, dtype=float) * dt
    x = 100.0 + 0.02 * t + 2.0 * np.sin(2.0 * np.pi * t / 8.0)
    x[400:405] += 40.0
    result = analyze_signal_quality(x, t, block_seconds=10.0, baseline_window_seconds=3.0)

    assert result["schema"] == "microns-single-roi-signal-qc-v1"
    assert result["timing"]["sample_count"] == 1200
    assert result["baseline_diagnostics"]["five_minute_block_median_range"] >= 0.0
    assert result["residual_diagnostics"]["fraction_above_positive_5mad"] >= 0.0
    assert set(result["event_count_sensitivity"]["baseline_percentile_to_threshold_sigma_to_count"]) == {
        "10", "20", "30"
    }
    assert "No acquisition saturation threshold" in result["limitations"][1]


def test_qc_rejects_invalid_timestamps():
    x = np.arange(20, dtype=float)
    t = np.arange(20, dtype=float)
    t[10] = t[9]
    with pytest.raises(ValueError, match="strictly increasing"):
        analyze_signal_quality(x, t)


def test_qc_is_finite_for_constant_trace():
    t = np.arange(200, dtype=float) * 0.1
    x = np.full(200, 12.0)
    result = analyze_signal_quality(x, t, block_seconds=2.0, baseline_window_seconds=1.0)
    assert result["residual_diagnostics"]["robust_mad_scale"] == 0.0
    assert result["derivative_diagnostics"]["fraction_of_steps_over_8mad"] == 0.0


def test_positive_excursion_threshold_is_centered_on_residual_median():
    from scipy.ndimage import percentile_filter

    dt = 0.1
    t = np.arange(1200, dtype=float) * dt
    # A slowly rising signal leaves a positive residual median under a
    # local lower-percentile baseline; the threshold must still be centered.
    x = 50.0 + 0.08 * t + 3.0 * np.sin(2.0 * np.pi * t / 7.0)
    x[300:310] += 35.0
    result = analyze_signal_quality(x, t, block_seconds=10.0, baseline_window_seconds=3.0)

    size = max(3, int(round(3.0 / dt)))
    if size % 2 == 0:
        size += 1
    baseline = percentile_filter(x, percentile=20.0, size=size, mode="reflect")
    residual = x - baseline
    center = np.median(residual)
    scale = robust_mad_scale(residual)
    expected = np.mean((residual - center) > 5.0 * scale)

    assert result["residual_diagnostics"]["fraction_above_positive_5mad"] == pytest.approx(expected)
