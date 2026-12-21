"""Quality-controlled analysis of a single MICrONS calcium-imaging ROI trace.

This module preserves the measured fluorescence trace and labels every derived
quantity explicitly. Threshold events are fluorescence events, not inferred
action potentials. dF/F is computed only when the caller explicitly requests
it and supplies a positive baseline estimate.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np


def validate_trace(trace: np.ndarray, timestamps: np.ndarray) -> dict[str, Any]:
    """Validate one-dimensional signal/time arrays without modifying them."""
    x = np.asarray(trace)
    t = np.asarray(timestamps, dtype=np.float64)
    if x.ndim != 1 or t.ndim != 1:
        raise ValueError("trace and timestamps must be one-dimensional")
    if x.size < 3 or x.size != t.size:
        raise ValueError("trace and timestamps must have equal length >= 3")
    if not np.issubdtype(x.dtype, np.number):
        raise ValueError("trace must be numeric")
    if not np.all(np.isfinite(x)):
        raise ValueError("trace contains non-finite values")
    if not np.all(np.isfinite(t)):
        raise ValueError("timestamps contain non-finite values")
    dt = np.diff(t)
    if np.any(dt <= 0):
        raise ValueError("timestamps must be strictly increasing")
    return {
        "sample_count": int(x.size),
        "duration_seconds": float(t[-1] - t[0]),
        "median_sampling_interval_seconds": float(np.median(dt)),
        "sampling_rate_hz_median": float(1.0 / np.median(dt)),
        "sampling_interval_cv": float(np.std(dt) / np.mean(dt)),
        "timestamp_monotonic": True,
    }


def estimate_baseline(
    trace: np.ndarray, timestamps: np.ndarray, *, window_seconds: float = 30.0,
    percentile: float = 20.0,
) -> np.ndarray:
    """Estimate slow fluorescence baseline using a local percentile filter."""
    from scipy.ndimage import percentile_filter

    x = np.asarray(trace, dtype=np.float64)
    t = np.asarray(timestamps, dtype=np.float64)
    validate_trace(x, t)
    if window_seconds <= 0:
        raise ValueError("window_seconds must be positive")
    if not 0.0 <= percentile <= 100.0:
        raise ValueError("percentile must be between 0 and 100")
    dt = float(np.median(np.diff(t)))
    size = max(3, int(round(window_seconds / dt)))
    if size % 2 == 0:
        size += 1
    # Reflect padding avoids artificial zero-valued edges.
    return percentile_filter(x, percentile=percentile, size=size, mode="reflect")


def robust_noise_scale(values: np.ndarray) -> float:
    """Return Gaussian-consistent MAD scale; zero is allowed for flat traces."""
    x = np.asarray(values, dtype=np.float64)
    median = float(np.median(x))
    return float(1.4826 * np.median(np.abs(x - median)))


def detect_fluorescence_events(
    trace: np.ndarray, baseline: np.ndarray, timestamps: np.ndarray, *,
    threshold_sigma: float = 3.0, refractory_seconds: float = 0.5,
) -> dict[str, Any]:
    """Detect positive fluorescence excursions; these are not spike times."""
    x = np.asarray(trace, dtype=np.float64)
    b = np.asarray(baseline, dtype=np.float64)
    t = np.asarray(timestamps, dtype=np.float64)
    if x.shape != b.shape or x.shape != t.shape:
        raise ValueError("trace, baseline, and timestamps must have equal shapes")
    if threshold_sigma <= 0 or refractory_seconds < 0:
        raise ValueError("threshold_sigma must be positive and refractory_seconds non-negative")
    residual = x - b
    noise = robust_noise_scale(residual)
    # A sparse trace can have an exactly zero MAD even when it contains
    # isolated positive transients. In that case retain a zero threshold and
    # require strictly positive residuals below; do not discard all events.
    threshold = threshold_sigma * noise
    candidates = np.flatnonzero(
        (residual[1:-1] >= residual[:-2])
        & (residual[1:-1] > residual[2:])
        & (residual[1:-1] >= threshold)
    ) + 1
    selected: list[int] = []
    last_time = -np.inf
    for index in candidates:
        if t[index] - last_time >= refractory_seconds:
            selected.append(int(index))
            last_time = float(t[index])
        elif selected and residual[index] > residual[selected[-1]]:
            selected[-1] = int(index)
            last_time = float(t[index])
    return {
        "event_sample_indices": selected,
        "event_times_seconds": [float(t[i]) for i in selected],
        "threshold": float(threshold),
        "noise_scale_mad": float(noise),
        "event_count": len(selected),
        "interpretation": "thresholded_calcium_fluorescence_events_not_action_potentials",
    }


def compute_dff(trace: np.ndarray, baseline: np.ndarray) -> np.ndarray:
    """Compute (F-F0)/F0; caller must provide a defensible positive F0."""
    x = np.asarray(trace, dtype=np.float64)
    f0 = np.asarray(baseline, dtype=np.float64)
    if x.shape != f0.shape:
        raise ValueError("trace and baseline must have equal shapes")
    if not np.all(np.isfinite(f0)) or np.any(f0 <= 0):
        raise ValueError("dF/F requires a finite, strictly positive baseline")
    return (x - f0) / f0


def autocorrelation_summary(
    values: np.ndarray, timestamps: np.ndarray, *, max_lag_seconds: float = 10.0,
) -> dict[str, Any]:
    """Compute descriptive autocorrelation after median-rate resampling.

    Irregular timestamps are linearly interpolated to a uniform grid. This is
    descriptive only and does not establish functional or causal connectivity.
    """
    x = np.asarray(values, dtype=np.float64)
    t = np.asarray(timestamps, dtype=np.float64)
    validate_trace(x, t)
    if max_lag_seconds <= 0:
        raise ValueError("max_lag_seconds must be positive")
    dt = float(np.median(np.diff(t)))
    grid = np.arange(t[0], t[-1] + 0.25 * dt, dt)
    y = np.interp(grid, t, x)
    y = y - np.mean(y)
    denom = float(np.dot(y, y))
    if denom <= np.finfo(float).eps:
        return {"lags_seconds": [], "autocorrelation": [], "interpretation": "constant_signal"}
    max_lag = min(len(y) - 1, int(max_lag_seconds / dt))
    # FFT-based linear autocorrelation avoids O(N^2) work on long recordings.
    from scipy.fft import irfft, next_fast_len, rfft

    nfft = next_fast_len(2 * len(y) - 1)
    spectrum = rfft(y, n=nfft)
    ac = irfft(spectrum * np.conjugate(spectrum), n=nfft)[:max_lag + 1] / denom
    return {
        "lags_seconds": (np.arange(max_lag + 1) * dt).astype(float).tolist(),
        "autocorrelation": ac.astype(float).tolist(),
        "resampling": "linear_interpolation_to_median_sampling_interval",
        "interpretation": "descriptive_temporal_autocorrelation_not_connectivity",
    }


def analyze_arrays(
    trace: np.ndarray, timestamps: np.ndarray, *,
    baseline_window_seconds: float = 30.0, baseline_percentile: float = 20.0,
    threshold_sigma: float = 3.0, refractory_seconds: float = 0.5,
    include_dff: bool = False,
) -> dict[str, Any]:
    """Run reproducible QC and descriptive analysis on one ROI."""
    x = np.asarray(trace)
    t = np.asarray(timestamps, dtype=np.float64)
    qc = validate_trace(x, t)
    baseline = estimate_baseline(
        x, t, window_seconds=baseline_window_seconds,
        percentile=baseline_percentile,
    )
    residual = np.asarray(x, dtype=np.float64) - baseline
    events = detect_fluorescence_events(
        x, baseline, t, threshold_sigma=threshold_sigma,
        refractory_seconds=refractory_seconds,
    )
    result: dict[str, Any] = {
        "analysis_schema": "microns-functional-signal-analysis-v1",
        "input": {
            "signal_name": "trace",
            "signal_interpretation": "NWB RoiResponseSeries fluorescence; not direct spikes",
            "sample_count": int(x.size),
            "dtype": str(x.dtype),
        },
        "quality_control": qc,
        "raw_signal_statistics": {
            "minimum": float(np.min(x)),
            "maximum": float(np.max(x)),
            "mean": float(np.mean(x)),
            "standard_deviation": float(np.std(x)),
            "median": float(np.median(x)),
        },
        "baseline": {
            "method": "local_percentile_filter",
            "window_seconds": float(baseline_window_seconds),
            "percentile": float(baseline_percentile),
            "minimum": float(np.min(baseline)),
            "maximum": float(np.max(baseline)),
        },
        "residual_statistics": {
            "mean": float(np.mean(residual)),
            "standard_deviation": float(np.std(residual)),
            "robust_noise_scale_mad": robust_noise_scale(residual),
        },
        "fluorescence_events": events,
        "temporal_autocorrelation": autocorrelation_summary(residual, t),
        "dff": None,
        "scientific_limitations": [
            "Fluorescence events are not electrophysiological action potentials.",
            "No deconvolution or spike-train inference is performed.",
            "dF/F is omitted unless explicitly requested; a positive baseline is required.",
            "A single ROI cannot establish pairwise functional connectivity or causality.",
            "Baseline and event parameters are analysis choices and require sensitivity analysis.",
        ],
    }
    if include_dff:
        dff = compute_dff(x, baseline)
        result["dff"] = {
            "formula": "(F-F0)/F0",
            "baseline_method": "local_percentile_filter",
            "minimum": float(np.min(dff)),
            "maximum": float(np.max(dff)),
            "mean": float(np.mean(dff)),
            "standard_deviation": float(np.std(dff)),
        }
    return result


def analyze_npz(input_path: Path, output_path: Path, **kwargs: Any) -> dict[str, Any]:
    """Load the acquisition NPZ and write a JSON report without altering it."""
    with np.load(input_path, allow_pickle=False) as archive:
        required = {"trace", "timestamps_seconds"}
        missing = required.difference(archive.files)
        if missing:
            raise ValueError(f"NPZ is missing required arrays: {sorted(missing)}")
        trace = np.array(archive["trace"], copy=True)
        timestamps = np.array(archive["timestamps_seconds"], copy=True)
    report = analyze_arrays(trace, timestamps, **kwargs)
    report["source_file"] = input_path.name
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True, help="Acquisition NPZ")
    parser.add_argument("--output", type=Path, default=Path("microns-functional-analysis.json"))
    parser.add_argument("--baseline-window-seconds", type=float, default=30.0)
    parser.add_argument("--baseline-percentile", type=float, default=20.0)
    parser.add_argument("--threshold-sigma", type=float, default=3.0)
    parser.add_argument("--refractory-seconds", type=float, default=0.5)
    parser.add_argument("--include-dff", action="store_true",
                        help="Compute dF/F only if the estimated baseline is strictly positive")
    args = parser.parse_args()
    try:
        report = analyze_npz(
            args.input, args.output,
            baseline_window_seconds=args.baseline_window_seconds,
            baseline_percentile=args.baseline_percentile,
            threshold_sigma=args.threshold_sigma,
            refractory_seconds=args.refractory_seconds,
            include_dff=args.include_dff,
        )
    except Exception as exc:
        parser.exit(2, f"MICrONS signal analysis failed: {exc}\n")
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
