"""Aggregate one-second neural power summaries; not clinical band interpretation."""
from __future__ import annotations

import numpy as np

from data.empirical.human_patchseq.acquire import _require

BANDS = ((1, 4), (4, 8), (8, 13), (13, 30), (30, 80), (80, 150), (150, 201))


def spectral_summary(values, rate):
    x = np.asarray(values, dtype=np.float64)
    _require(x.ndim == 2 and x.shape[0] == int(rate) == 500
             and rate == 500. and 0 < x.shape[1] <= 8, "expected bounded 1s 500Hz window")
    valid = np.isfinite(x).all(axis=0)
    data = x[:, valid]
    n = x.shape[0]
    names = [f"{lo}_{hi}Hz_exclusive_upper" for lo, hi in BANDS]
    result = {
        "frequency_resolution_hz": rate / n, "finite_channels": int(valid.sum()),
        "excluded_nonfinite_channels": int((~valid).sum()), "zero_power_channels": 0,
        "mean_demeaned_variance_v2": None, "mean_band_power_1_to_200Hz_v2": None,
        "mean_power_outside_1_to_200Hz_v2": None, "max_parseval_error_v2": None,
        "band_power_v2": dict.fromkeys(names), "band_fractions": dict.fromkeys(names),
    }
    if not data.shape[1]:
        return result
    data = data - data.mean(axis=0)
    freq = np.fft.rfftfreq(n, d=1. / rate)
    # Rectangular periodogram, density in volts squared per Hz.
    density = np.abs(np.fft.rfft(data, axis=0))**2 / (rate*n)
    density[1:-1] *= 2
    df = rate / n
    power = density * df
    var = np.mean(data**2, axis=0)
    err = np.abs(power.sum(axis=0) - var)
    _require(np.isfinite(power).all() and np.allclose(power.sum(axis=0), var,
                                                     rtol=1e-10, atol=1e-30), "Parseval check failed")
    band = np.array([power[(freq >= lo) & (freq < hi)].sum(axis=0).mean() for lo, hi in BANDS])
    total = float(band.sum())
    outside = float(power[(freq < 1) | (freq >= 201)].sum(axis=0).mean())
    result.update({
        "zero_power_channels": int(np.count_nonzero(var == 0)),
        "mean_demeaned_variance_v2": float(var.mean()),
        "mean_band_power_1_to_200Hz_v2": total,
        "mean_power_outside_1_to_200Hz_v2": outside,
        "max_parseval_error_v2": float(err.max()),
        "band_power_v2": dict(zip(names, map(float, band))),
        "band_fractions": dict(zip(names, (map(float, band / total) if total > 0 else [None]*len(names)))),
    })
    return result
