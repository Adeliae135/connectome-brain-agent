import numpy as np
import pytest

from data.empirical.microns.functional_signal_analysis import (
    analyze_arrays,
    compute_dff,
    detect_fluorescence_events,
    validate_trace,
)


def test_validate_trace_reports_sampling_and_duration():
    t = np.arange(10, dtype=float) * 0.1
    result = validate_trace(np.ones(10), t)
    assert result["sample_count"] == 10
    assert result["sampling_rate_hz_median"] == pytest.approx(10.0)
    assert result["timestamp_monotonic"] is True


def test_validate_trace_rejects_non_monotonic_time():
    with pytest.raises(ValueError, match="strictly increasing"):
        validate_trace(np.ones(4), np.array([0.0, 0.1, 0.1, 0.3]))


def test_dff_requires_positive_baseline():
    with pytest.raises(ValueError, match="strictly positive"):
        compute_dff(np.array([1.0, 2.0]), np.array([1.0, 0.0]))


def test_event_detector_labels_fluorescence_not_spikes():
    t = np.arange(101, dtype=float) * 0.1
    baseline = np.zeros(101)
    trace = np.zeros(101)
    trace[30] = 10.0
    trace[31] = 4.0
    trace[70] = 12.0
    result = detect_fluorescence_events(
        trace, baseline, t, threshold_sigma=2.0, refractory_seconds=0.5
    )
    assert result["event_count"] == 2
    assert result["interpretation"].startswith("thresholded_calcium_fluorescence")


def test_sparse_positive_transients_are_detected_when_mad_is_zero():
    t = np.arange(101, dtype=float) * 0.1
    baseline = np.zeros(101)
    trace = np.zeros(101)
    trace[30] = 10.0
    trace[70] = 12.0
    result = detect_fluorescence_events(
        trace, baseline, t, threshold_sigma=3.0, refractory_seconds=0.5
    )
    assert result["noise_scale_mad"] == 0.0
    assert result["event_sample_indices"] == [30, 70]


def test_autocorrelation_handles_long_recording():
    from data.empirical.microns.functional_signal_analysis import autocorrelation_summary

    t = np.arange(40000, dtype=float) * 0.15879
    x = np.sin(np.arange(40000, dtype=float) / 100.0)
    result = autocorrelation_summary(x, t, max_lag_seconds=2.0)
    assert result["autocorrelation"][0] == pytest.approx(1.0)
    assert len(result["autocorrelation"]) > 1


def test_analysis_keeps_dff_absent_by_default():
    t = np.arange(200, dtype=float) * 0.1
    x = 100.0 + 2.0 * np.sin(np.arange(200) / 10.0)
    result = analyze_arrays(x, t)
    assert result["dff"] is None
    assert result["input"]["signal_interpretation"].endswith("not direct spikes")
    assert result["quality_control"]["sample_count"] == 200
