# MICrONS session 4 scan 7 field 4 mask 1136 fluorescence pilot

## Acquisition provenance

- Dataset: DANDI:000402
- NWB asset: `sub-17797/sub-17797_ses-4-scan-7_behavior+image+ophys.nwb`
- Acquisition workflow run: [50891945484](https://github.com/Adeliae135/connectome-brain-agent/actions/runs/50891945484)
- Artifact ID: `17478055258`
- Session / scan / field: `4 / 7 / 4`
- mask_id: `1136`
- ScanUnit unit_id: `3686`
- mapped pt_root_id: `864691135741176683`
- PlaneSegmentation row position: `1135`
- RoiResponseSeries column position: `1135`
- Source array shape (time, ROI): `40000 x 1389`
- Selected sample interval: `[0, 40000)`
- NPZ SHA-256: `7669fbc73cdfa535f01a5346b9c3a39e5b080eed04d21fb0f36d4ae9dd04bd5e`

The acquisition used remote HTTP range access and extracted only the selected ROI column and time window. The full approximately 70.96 GB NWB asset was not downloaded.

## Signal quality and descriptive statistics

| Metric | Result |
|---|---:|
| Samples | 40,000 |
| Dtype | float32 |
| Duration (first to last timestamp) | 6,350.6373 s (105.844 min) |
| Median sampling interval | 0.1587904 s |
| Median sampling rate | 6.29761 Hz |
| Sampling interval CV | 0.0022473 |
| Raw minimum | -182.0865 |
| Raw maximum | 739.4260 |
| Raw mean | 44.8414 |
| Raw standard deviation | 61.4282 |
| Raw median | 38.8862 |

Timestamps are finite and strictly increasing.

## Default fluorescence analysis

Parameters: 30 s local 20th-percentile baseline, threshold 3 x Gaussian-consistent MAD, and 0.5 s refractory interval.

| Metric | Result |
|---|---:|
| Baseline minimum / maximum | -80.8231 / 174.2316 |
| Positive baseline fraction | 62.47% |
| Residual mean | 37.3061 |
| Residual standard deviation | 56.7176 |
| Robust residual noise scale (MAD) | 36.3795 |
| Event threshold | 109.1384 |
| Detected fluorescence excursions | 870 |
| Residual autocorrelation near 1 s | 0.5988 |
| Residual autocorrelation near 5 s | 0.1003 |

dF/F was omitted because the estimated baseline is not strictly positive across the full trace. The 870 events are thresholded calcium-fluorescence excursions, not action potentials, spike counts, or firing rates.

## Sensitivity analysis

Detected event counts under alternate baseline windows, percentiles, and thresholds (0.5 s refractory interval):

| Baseline window | Percentile | 2 x MAD | 3 x MAD | 4 x MAD | 5 x MAD |
|---:|---:|---:|---:|---:|---:|
| 10 s | 10 | 3016 | 1168 | 523 | 288 |
| 10 s | 20 | 2244 | 871 | 414 | 250 |
| 10 s | 30 | 1851 | 743 | 366 | 220 |
| 30 s | 10 | 2837 | 1171 | 534 | 287 |
| 30 s | 20 | 2026 | 870 | 427 | 246 |
| 30 s | 30 | 1605 | 700 | 366 | 232 |
| 60 s | 10 | 2820 | 1182 | 532 | 284 |
| 60 s | 20 | 2019 | 854 | 419 | 257 |
| 60 s | 30 | 1585 | 701 | 363 | 240 |
| 120 s | 10 | 2816 | 1171 | 536 | 287 |
| 120 s | 20 | 2033 | 868 | 436 | 258 |
| 120 s | 30 | 1563 | 693 | 366 | 237 |

Counts are materially parameter-dependent and must not be interpreted as biological ground truth.

## Comparison with previously analyzed ROIs

| Metric | mask 485 | mask 766 | mask 1136 |
|---|---:|---:|---:|
| Samples | 40,000 | 40,000 | 40,000 |
| Raw standard deviation | 108.48 | 140.68 | 61.43 |
| Detected fluorescence excursions | 1,093 | 1,193 | 870 |
| Residual autocorrelation near 1 s | 0.6590 | 0.7415 | 0.5988 |
| Residual autocorrelation near 5 s | 0.1278 | 0.2704 | 0.1003 |

This is a descriptive comparison of three selected ROIs. Different signal amplitudes or autocorrelation profiles do not establish cell identity, cell type, functional independence, synaptic efficacy, or causal connectivity. The candidate-selection distances and registration scores are selection heuristics, not proof of biological independence.

## Interpretation limits

- The measured signal is calcium fluorescence from an NWB RoiResponseSeries, not direct electrophysiology.
- No deconvolution or spike-train inference was performed.
- A single ROI cannot establish pairwise functional connectivity or causality.
- No neuronal model parameters were calibrated or changed from this trace.
- The selected ROI/root correspondence follows the documented ScanUnit/coregistration mapping; it is not a new independent proof of cell identity.
