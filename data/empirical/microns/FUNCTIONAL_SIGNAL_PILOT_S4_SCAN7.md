# MICrONS single-ROI fluorescence pilot: session 4 / scan 7 / field 4 / mask 485

## Provenance

- Dataset: DANDI:000402, MICrONS functional imaging
- Subject: `sub-17797`
- Session / scan: `4 / 7`
- Field / mask: `4 / 485`
- Source: one ROI fluorescence trace streamed from the NWB acquisition artifact; the source NPZ is retained unchanged.
- Samples: 40,000 (`float32`)
- Time span: 6,350.637 s (105.844 min, first-to-last timestamp)
- Median sampling interval: 0.158790 s (6.29761 Hz)
- Sampling-interval coefficient of variation: 0.002247
- Timestamp order: strictly increasing; no non-finite values.

This is one calcium-imaging fluorescence ROI, not an electrophysiological recording.

## Default descriptive analysis

Analyzer settings: 30 s local percentile baseline, 20th percentile, event threshold 3 × robust MAD scale, 0.5 s refractory interval. dF/F was not requested.

| Metric | Result |
|---|---:|
| Raw fluorescence minimum | -189.8314 |
| Raw fluorescence maximum | 1,210.0098 |
| Raw fluorescence mean | 44.2790 |
| Raw fluorescence standard deviation | 108.4812 |
| Estimated baseline minimum / maximum | -57.7047 / 114.8961 |
| Fraction of baseline samples above zero | 21.235% |
| Residual robust MAD scale (Gaussian-consistent) | 51.8613 |
| Event threshold | 155.5840 |
| Detected fluorescence excursions | 1,093 |
| Temporal autocorrelation at one sample lag | 0.9212 |
| Temporal autocorrelation at about 1.59 s | 0.4981 |
| Temporal autocorrelation at about 4.76 s | 0.1374 |

The estimated baseline is not strictly positive (only 21.235% of samples are positive), so dF/F is intentionally omitted. Do not interpret the 1,093 detected excursions as spike count or neuronal firing rate.

## Parameter sensitivity

Event counts are highly dependent on analysis settings. The table below varies the baseline window and percentile while holding threshold at 3 × MAD and refractory interval at 0.5 s.

| Baseline window | 10th percentile | 20th percentile | 30th percentile |
|---:|---:|---:|---:|
| 10 s | 1,383 | 1,086 | 972 |
| 30 s | 1,370 | 1,093 | 940 |
| 60 s | 1,328 | 1,100 | 946 |
| 120 s | 1,322 | 1,098 | 934 |

At the default 30 s / 20th-percentile baseline, changing only the threshold gives:

| Threshold | Detected excursions |
|---:|---:|
| 2 × MAD | 2,120 |
| 3 × MAD | 1,093 |
| 4 × MAD | 629 |
| 5 × MAD | 411 |

This sensitivity is substantial. These are operational signal-processing choices, not biological ground truth. The event count should not be used as a calibrated activity estimate until the baseline and event detector are validated against appropriate ground-truth or independently reviewed data.

## Interpretation and limits

1. The signal is a calcium-imaging fluorescence trace; detected peaks are thresholded fluorescence excursions, **not** electrophysiological action potentials.
2. No deconvolution or spike-train inference is performed.
3. Autocorrelation describes temporal dependence within this one trace. It does not establish functional connectivity, directionality, or causality.
4. One ROI is insufficient to calibrate neuronal dynamics or infer a cell-wide activity model.
5. The negative raw and baseline values require understanding the source fluorescence preprocessing and baseline semantics before choosing a dF/F transformation.
6. Next validation should examine the NWB acquisition metadata and fluorescence preprocessing, review representative trace segments, test detector stability against artifact/noise segments, and acquire multiple independently mapped ROIs before attempting cross-cell comparisons.

## Reproducibility

The analysis report was generated from the bounded 40,000-sample NPZ artifact using the repository's `data/empirical/microns/functional_signal_analysis.py` implementation. The input artifact was not modified. The full machine-readable output and sensitivity grid are retained separately from this repository note.
