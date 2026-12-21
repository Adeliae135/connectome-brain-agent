# MICrONS session 4 / scan 7 / field 4 / mask 766 functional signal pilot

## Acquisition provenance

- Dataset: DANDI:000402
- DANDI version: `0.230307.2132`
- Subject: `sub-17797`
- NWB asset ID: `9f5b1624-ea1c-4eb4-9f45-e4a39398ff2b`
- Session: `4-scan-7`
- Field: 4
- mask_id: 766
- PlaneSegmentation row position: 765
- RoiResponseSeries column position: 765
- Source matrix shape: 40,000 × 1,389 (time × ROI)
- Selected samples: [0, 40,000), 40,000 samples
- Acquisition timestamp: 2026-12-21T19:56:25.334601+00:00
- Derived NPZ SHA-256: `18f43c5e9b5bfa2adb8d1d30f42eb85cff70dc5c931a640676d76ba1e26885a4`
- Full NWB asset size: 70,959,637,818 bytes; full NWB was not downloaded. HTTP range access selected only the requested ROI column and sample window.

The candidate's exact structural root ID from the previously documented ScanUnit/coregistration join is `864691136100839029`. The mapping is a documented correspondence, not a claim of transcriptomic or physiological cell identity.

## QC and signal summary

The trace and explicit timestamps passed validation:

| Metric | Result |
|---|---:|
| Samples | 40,000 |
| Duration (first to last timestamp) | 6,350.6373 s (105.844 min) |
| Median sampling interval | 0.1587904 s |
| Median sampling rate | 6.29761 Hz |
| Sampling interval CV | 0.0022473 |
| Timestamp order | Strictly increasing |
| Raw minimum | -165.1989 |
| Raw maximum | 1,442.2649 |
| Raw mean | 66.4391 |
| Raw standard deviation | 140.6785 |
| Raw median | 28.3193 |

## Default descriptive signal analysis

Parameters match the first ROI pilot:
- Local percentile baseline: 30-second window, 20th percentile.
- Robust residual scale: 1.4826 × median absolute deviation (MAD).
- Fluorescence excursion threshold: 3 × residual MAD scale.
- Refractory interval: 0.5 seconds.
- Temporal autocorrelation computed after linear resampling to the median sample interval.

Results:

| Metric | Result |
|---|---:|
| Baseline minimum | -79.1905 |
| Baseline maximum | 355.2701 |
| Fraction of baseline samples > 0 | 28.775% |
| Residual mean | 71.6002 |
| Residual standard deviation | 120.8924 |
| Residual robust MAD scale | 56.6137 |
| Event threshold (3 × MAD) | 169.8410 |
| Thresholded fluorescence excursions | 1,193 |
| Residual autocorrelation at ~1 s | 0.7415 |
| Residual autocorrelation at ~5 s | 0.2704 |
| Residual autocorrelation at ~10 s | 0.0856 |

dF/F was not computed because the estimated baseline is not strictly positive over the complete recording. Negative baseline values were not clipped or normalized away.

## Event detector sensitivity

Detected event counts vary with baseline window, percentile, and threshold. The following table holds the threshold at 3 × MAD and refractory interval at 0.5 seconds:

| Baseline window | P10 | P20 | P30 |
|---:|---:|---:|---:|
| 10 s | 1,368 | 1,126 | 1,005 |
| 30 s | 1,415 | 1,193 | 1,018 |
| 60 s | 1,404 | 1,187 | 1,040 |
| 120 s | 1,395 | 1,175 | 1,025 |

At the default 30-second / P20 baseline:
- 2 × MAD: 2,095 events
- 3 × MAD: 1,193 events
- 4 × MAD: 732 events
- 5 × MAD: 506 events

These counts are parameter-dependent signal-processing outputs, not ground-truth biological events, spike counts, or firing rates.

## Side-by-side comparison with the first ROI

Both traces were analyzed with the same implementation and default parameters.

| Metric | mask 485 | mask 766 |
|---|---:|---:|
| Root ID | `864691135842963683` | `864691136100839029` |
| Samples | 40,000 | 40,000 |
| Duration | 105.844 min | 105.844 min |
| Median sampling rate | 6.29761 Hz | 6.29761 Hz |
| Raw mean | 44.2790 | 66.4391 |
| Raw standard deviation | 108.4812 | 140.6785 |
| Raw minimum | -189.8314 | -165.1989 |
| Raw maximum | 1,210.0098 | 1,442.2649 |
| Baseline-positive fraction | 21.235% | 28.775% |
| Detected fluorescence excursions | 1,093 | 1,193 |
| Residual autocorrelation ~1 s | 0.6590 | 0.7415 |
| Residual autocorrelation ~5 s | 0.1278 | 0.2704 |
| Residual autocorrelation ~10 s | -0.0052 | 0.0856 |

The two traces differ in amplitude distribution and short-timescale temporal autocorrelation under this preprocessing. This is descriptive only. It does not establish different cell types, firing rates, functional connectivity, or causal relationships. Differences may also reflect ROI signal quality, imaging/preprocessing, baseline behavior, and other measurement factors.

## Interpretation limits and next validation

- These are calcium-imaging fluorescence traces, not direct electrophysiological spike trains.
- No deconvolution or spike-train inference was performed.
- Two ROIs are insufficient to estimate population-level activity or functional connectivity.
- Temporal autocorrelation is within-trace temporal structure, not between-cell connectivity.
- A structural root-ID mapping does not prove that the measured fluorescence reflects a particular synaptic pathway.
- Baseline and event counts are sensitive to analysis choices; manual review of signal/artifact segments and acquisition/preprocessing metadata is still needed.
- Do not calibrate neuronal dynamics or change model defaults based on these two descriptive traces.

## Reproducibility

The analysis uses the repository's `data/empirical/microns/functional_signal_analysis.py` implementation and the default settings documented in `FUNCTIONAL_SIGNAL_ANALYSIS.md`. The NPZ and manifest remain workflow artifacts; no raw NWB, NPZ, or microscopy volume is committed here.
