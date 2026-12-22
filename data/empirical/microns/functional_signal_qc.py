"""Signal-quality diagnostics for MICrONS single-ROI fluorescence traces.

This module reports descriptive diagnostics only. It does not infer motion,
neuropil contamination, clipping, spikes, firing rates, or connectivity.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
from scipy.ndimage import median_filter, percentile_filter
from scipy.stats import skew, theilslopes

from data.empirical.microns.functional_signal_analysis import (
    detect_fluorescence_events,
    validate_trace,
)


def robust_mad_scale(values: np.ndarray) -> float:
    """Gaussian-consistent MAD scale."""
    x = np.asarray(values, dtype=np.float64)
    center = float(np.median(x))
    return float(1.4826 * np.median(np.abs(x - center)))


def _max_true_run(mask: np.ndarray) -> int:
    mask = np.asarray(mask, dtype=bool)
    if not np.any(mask):
        return 0
    edges = np.diff(np.r_[False, mask, False].astype(np.int8))
    starts = np.flatnonzero(edges == 1)
    ends = np.flatnonzero(edges == -1)
    return int(np.max(ends - starts))


def _block_medians(values: np.ndarray, block_size: int) -> np.ndarray:
    x = np.asarray(values, dtype=np.float64)
    return np.asarray(
        [np.median(x[i:i + block_size]) for i in range(0, x.size, block_size)],
        dtype=np.float64,
    )


def _baseline(x: np.ndarray, dt: float, window_seconds: float, percentile: float) -> np.ndarray:
    size = max(3, int(round(window_seconds / dt)))
    if size % 2 == 0:
        size += 1
    return percentile_filter(x, percentile=percentile, size=size, mode="reflect")


def analyze_signal_quality(
    trace: np.ndarray,
    timestamps: np.ndarray,
    *,
    block_seconds: float = 300.0,
    baseline_window_seconds: float = 30.0,
) -> dict[str, Any]:
    """Compute drift, residual-shape, excursion, derivative, and sensitivity metrics."""
    x = np.asarray(trace, dtype=np.float64)
    t = np.asarray(timestamps, dtype=np.float64)
    timing = validate_trace(x, t)
    if block_seconds <= 0 or baseline_window_seconds <= 0:
        raise ValueError("block and baseline windows must be positive")

    dt = float(timing["median_sampling_interval_seconds"])
    block_size = max(1, int(round(block_seconds / dt)))
    baseline_size = max(3, int(round(baseline_window_seconds / dt)))
    if baseline_size % 2 == 0:
        baseline_size += 1

    b20 = _baseline(x, dt, baseline_window_seconds, 20.0)
    residual = x - b20
    noise = robust_mad_scale(residual)
    residual_center = float(np.median(residual))
    threshold_5mad = 5.0 * noise
    # Express the excursion relative to the same center used by MAD.
    # Comparing residual directly with 5*MAD incorrectly assumes its median is zero.
    extreme = (residual - residual_center) > threshold_5mad

    baseline_blocks = _block_medians(b20, block_size)
    raw_blocks = _block_medians(x, block_size)
    block_times = np.arange(baseline_blocks.size, dtype=np.float64) * block_seconds
    if baseline_blocks.size >= 2:
        slope = float(theilslopes(baseline_blocks, block_times).slope * 60.0)
    else:
        slope = 0.0

    median_baseline = median_filter(x, size=baseline_size, mode="reflect")
    alternative_residual = x - median_baseline
    derivative = np.diff(x)
    derivative_scale = robust_mad_scale(derivative)
    derivative_center = float(np.median(derivative))
    derivative_outliers = (
        np.abs(derivative - derivative_center) > 8.0 * derivative_scale
        if derivative_scale > 0 else np.zeros(derivative.shape, dtype=bool)
    )

    raw_quantiles = np.quantile(x, [0.01, 0.05, 0.25, 0.50, 0.75, 0.95, 0.99])
    residual_scale = robust_mad_scale(residual)
    sensitivity: dict[str, dict[str, int]] = {}
    for percentile in (10, 20, 30):
        baseline = _baseline(x, dt, baseline_window_seconds, float(percentile))
        counts: dict[str, int] = {}
        for sigma in (2, 3, 4, 5):
            counts[str(sigma)] = int(detect_fluorescence_events(
                x, baseline, t, threshold_sigma=float(sigma), refractory_seconds=0.5
            )["event_count"])
        sensitivity[str(percentile)] = counts

    return {
        "schema": "microns-single-roi-signal-qc-v1",
        "timing": timing,
        "baseline_configuration": {
            "method": "local_percentile_filter",
            "window_seconds": float(baseline_window_seconds),
            "percentile": 20.0,
            "block_seconds": float(block_seconds),
        },
        "raw_signal": {
            "minimum": float(np.min(x)),
            "maximum": float(np.max(x)),
            "mean": float(np.mean(x)),
            "standard_deviation": float(np.std(x)),
            "median": float(np.median(x)),
            "quantiles_p01_p05_p25_p50_p75_p95_p99": raw_quantiles.tolist(),
            "five_minute_block_median_range": float(np.ptp(raw_blocks)),
        },
        "baseline_diagnostics": {
            "minimum": float(np.min(b20)),
            "maximum": float(np.max(b20)),
            "positive_fraction": float(np.mean(b20 > 0)),
            "five_minute_block_median_range": float(np.ptp(baseline_blocks)),
            "theil_sen_slope_units_per_minute": slope,
            "p20_minus_rolling_median_baseline_median": float(np.median(b20 - median_baseline)),
        },
        "residual_diagnostics": {
            "mean": float(np.mean(residual)),
            "median": float(np.median(residual)),
            "standard_deviation": float(np.std(residual)),
            "robust_mad_scale": float(residual_scale),
            "median_in_mad_units": float(np.median(residual) / residual_scale) if residual_scale else None,
            "skewness": float(skew(residual, bias=False)) if np.std(residual) > np.finfo(float).eps else 0.0,
            "positive_fraction": float(np.mean(residual > 0)),
            "fraction_above_positive_5mad": float(np.mean(extreme)),
            "maximum_consecutive_samples_above_positive_5mad": _max_true_run(extreme),
            "maximum_consecutive_samples_above_positive_5mad_seconds": float(_max_true_run(extreme) * dt),
        },
        "derivative_diagnostics": {
            "derivative_mad_scale": float(derivative_scale),
            "fraction_of_steps_over_8mad": float(np.mean(derivative_outliers)),
            "maximum_absolute_step": float(np.max(np.abs(derivative))),
        },
        "alternative_baseline_comparison": {
            "method": "30-second rolling median",
            "residual_median": float(np.median(alternative_residual)),
            "residual_mean": float(np.mean(alternative_residual)),
            "residual_mad_scale": float(robust_mad_scale(alternative_residual)),
            "residual_positive_fraction": float(np.mean(alternative_residual > 0)),
        },
        "event_count_sensitivity": {
            "baseline_percentile_to_threshold_sigma_to_count": sensitivity,
            "interpretation": "parameter sensitivity, not a confidence interval",
        },
        "limitations": [
            "Single-ROI fluorescence cannot identify motion or neuropil contamination by itself.",
            "No acquisition saturation threshold or camera bit-depth metadata is assumed; clipping is not diagnosed.",
            "Derivative outliers and positive excursions are descriptive flags, not artifact labels.",
            "Fluorescence events are not action potentials or inferred firing rates.",
            "No deconvolution, spike inference, connectivity, or causal inference is performed.",
        ],
    }


def analyze_npz(path: Path, roi_id: str) -> dict[str, Any]:
    """Analyze an acquisition NPZ and include its content hash."""
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    with np.load(path, allow_pickle=False) as archive:
        required = {"trace", "timestamps_seconds"}
        missing = required.difference(archive.files)
        if missing:
            raise ValueError(f"{path} is missing arrays: {sorted(missing)}")
        trace = np.array(archive["trace"], copy=True)
        timestamps = np.array(archive["timestamps_seconds"], copy=True)
    result = analyze_signal_quality(trace, timestamps)
    result["roi_id"] = str(roi_id)
    result["source_file"] = path.name
    result["source_sha256"] = digest
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input", action="append", required=True, metavar="ROI_ID=NPZ",
        help="ROI label and NPZ path; repeat once per ROI",
    )
    parser.add_argument("--output", type=Path, default=Path("microns-signal-qc.json"))
    args = parser.parse_args()
    results = []
    for item in args.input:
        if "=" not in item:
            parser.error("--input must use ROI_ID=NPZ")
        roi_id, filename = item.split("=", 1)
        if not roi_id or not filename:
            parser.error("--input must use non-empty ROI_ID and NPZ path")
        results.append(analyze_npz(Path(filename), roi_id))
    payload = {
        "schema": "microns-six-roi-qc-report-v1",
        "roi_count": len(results),
        "analysis": results,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps(payload, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
