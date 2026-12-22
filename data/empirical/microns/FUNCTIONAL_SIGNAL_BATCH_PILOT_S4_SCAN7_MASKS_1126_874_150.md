# MICrONS Functional Signal Batch Analysis — Session 4 / Scan 7 / Field 4

**Acquisition run:** [GitHub Actions run #50939582116](https://github.com/Adeliae135/connectome-brain-agent/actions/runs/50939582116)  
**Acquisition workflow:** `.github/workflows/microns-functional-trace-batch-acquisition.yml`  
**Dataset:** DANDI:000402, version `0.230307.2132`  
**NWB asset:** `sub-17797/sub-17797_ses-4-scan-7_behavior+image+ophys.nwb`  
**Subject/session:** `sub-17797`, session 4, scan 7, field 4  
**Acquisition window:** samples [0, 40000), 40,000 samples per ROI  
**Source array shape:** (40000, 1389), time × ROI  
**Acquisition result:** all three requested ROIs succeeded; zero failures.

## 1. Acquisition integrity

The workflow acquired mask IDs 1126, 874, and 150 sequentially. Each NPZ passed the workflow's validation for required arrays, finite one-dimensional trace/timestamp arrays, strictly increasing timestamps, expected sample count, and manifest/hash consistency.

| mask_id | PlaneSegmentation row | RoiResponseSeries column | NPZ SHA-256 | Artifact ID | ZIP SHA-256 |
|---:|---:|---:|---|---:|---|
| 1126 | 1125 | 1125 | `3fcf1b4055810a36cc4c0f924765a8546a9a662cdc8754227911a7f517fd3c82` | 17497518195 | `94d39c73661067e62a64ebc0f0f6f0a3fc568248f454d2fc878b837a7a8a2adc` |
| 874 | 873 | 873 | `d7745481ac761a4b430114db0b92b8857c751a993df20863062d29dd31371152` | 17497114321 | `b43d51b63e1415a70fb432e3112a330ebc256f12d3579ce4e4aae1f136291738` |
| 150 | 149 | 149 | `9abf0d33f74359f3afd205ecac5f0234ad5f851e3ed1ce1ded64bccd762a8a60` | 17497057790 | `1a1188d8b8bb71af5e32b149e91e4edfce3642eff1825d3d7de3d5947abd4665` |

The source NWB asset is approximately 70.96 GB. Acquisition used HTTP range access and streamed only the selected ROI column and selected time window; the full NWB was not downloaded. All three manifests record explicit timestamps and `unit: n.a.`.

## 2. Analysis protocol

The three traces were analyzed with the repository's `data/empirical/microns/functional_signal_analysis.py` algorithm and its defaults:

- Baseline: local percentile filter, 30-second window, 20th percentile, reflect padding.
- Noise: Gaussian-consistent robust MAD scale, `1.4826 × median(|residual − median(residual)|)`.
- Fluorescence events: positive local maxima at or above 3× robust MAD, 0.5-second refractory interval.
- Temporal autocorrelation: linear interpolation to the median sampling interval, then FFT-based linear autocorrelation. The reported ~1 s and ~5 s values are the samples at the nearest returned lags (0.953 s and 4.923 s for this recording).
- dF/F: omitted because the estimated baseline is not strictly positive across the complete trace for any of these ROIs.

No filtering, detrending, deconvolution, spike inference, or model fitting was added. Values below are descriptive outputs of this fixed analysis configuration.

## 3. Main results

All three traces contain 40,000 samples over 6,350.637 seconds (105.844 minutes), with median sampling interval 158.790 ms (6.298 Hz). Sampling interval CV is 0.002247 for all three.

| Metric | mask 1126 | mask 874 | mask 150 |
|---|---:|---:|---:|
| Raw minimum | -230.01 | -266.60 | -305.13 |
| Raw maximum | 3,376.71 | 3,176.19 | 4,729.37 |
| Raw mean | 208.64 | 237.53 | 278.48 |
| Raw standard deviation | 419.34 | 437.90 | 613.95 |
| Baseline minimum | -106.29 | -118.20 | -147.16 |
| Baseline maximum | 906.67 | 991.33 | 2,119.18 |
| Positive baseline fraction | 33.44% | 39.79% | 28.44% |
| Residual mean | 197.95 | 207.25 | 242.63 |
| Residual standard deviation | 360.21 | 360.71 | 467.01 |
| Robust MAD noise scale | 99.69 | 113.30 | 108.00 |
| 3×MAD threshold | 299.08 | 339.90 | 323.99 |
| Fluorescence event count | 1,624 | 1,605 | 1,682 |
| Autocorrelation near 1 s (0.953 s lag) | 0.8160 | 0.8164 | 0.8645 |
| Autocorrelation near 5 s (4.923 s lag) | 0.3397 | 0.3042 | 0.4145 |
| dF/F | omitted | omitted | omitted |

The positive baseline fraction is low for all three ROIs (28–40%). Therefore, dF/F is not reported. The residual mean is also large relative to the robust noise scale, indicating that this local percentile baseline does not center the full residual distribution around zero for these traces. The high raw maxima and standard deviations suggest strong positive excursions or nonstationary fluorescence components; they should be investigated before treating event counts as stable activity measures.

## 4. Event-detection sensitivity

At the fixed 30-second / 20th-percentile baseline, changing only the event threshold changes counts as follows:

| mask_id | 2×MAD | 3×MAD | 4×MAD | 5×MAD |
|---:|---:|---:|---:|---:|
| 1126 | 2,151 | 1,624 | 1,301 | 1,070 |
| 874 | 2,153 | 1,605 | 1,225 | 953 |
| 150 | 2,190 | 1,682 | 1,369 | 1,136 |

At 3×MAD, changing baseline window and percentile gives:

| mask_id | Window | P10 | P20 | P30 |
|---:|---:|---:|---:|---:|
| 1126 | 10 s | 1,684 | 1,518 | 1,398 |
| 1126 | 30 s | 1,761 | 1,624 | 1,481 |
| 1126 | 60 s | 1,769 | 1,643 | 1,495 |
| 1126 | 120 s | 1,763 | 1,640 | 1,493 |
| 874 | 10 s | 1,700 | 1,590 | 1,456 |
| 874 | 30 s | 1,711 | 1,605 | 1,428 |
| 874 | 60 s | 1,714 | 1,616 | 1,449 |
| 874 | 120 s | 1,724 | 1,608 | 1,448 |
| 150 | 10 s | 1,715 | 1,584 | 1,454 |
| 150 | 30 s | 1,808 | 1,682 | 1,541 |
| 150 | 60 s | 1,809 | 1,691 | 1,548 |
| 150 | 120 s | 1,807 | 1,702 | 1,581 |

The 3×MAD counts are not invariant to baseline or threshold choices. The range across the tested baseline configurations is approximately 1,398–1,769 for mask 1126, 1,428–1,724 for mask 874, and 1,454–1,809 for mask 150. These are parameter-sensitivity ranges, not confidence intervals.

## 5. Six-ROI descriptive comparison

The three new ROIs extend the existing pilot set (masks 485, 766, and 1136). The older values below are from their previously documented analyses. All six were analyzed with the same 30-second / P20 / 3×MAD event configuration.

| mask_id | Raw SD | Fluorescence events | Autocorr ~1 s | Autocorr ~5 s |
|---:|---:|---:|---:|---:|
| 485 | 108.48 | 1,093 | 0.6590 | 0.1278 |
| 766 | 140.68 | 1,193 | 0.7415 | 0.2704 |
| 1136 | 61.43 | 870 | 0.5988 | 0.1003 |
| 1126 | 419.34 | 1,624 | 0.8041 | 0.3347 |
| 874 | 437.90 | 1,605 | 0.8050 | 0.2996 |
| 150 | 613.95 | 1,682 | 0.8550 | 0.4098 |

The new three traces have substantially larger raw standard deviations and higher short-lag autocorrelation than the previous three. This is a meaningful heterogeneity signal for the next QC stage, but it does **not** establish higher firing rates, stronger neural activity, cell identity, or functional coupling. Differences may reflect fluorescence scale, ROI quality, baseline drift, neuropil contamination, motion/artifact, or biological variation.

## 6. Interpretation boundaries and next work

- A fluorescence event is a thresholded calcium-fluorescence local maximum, not an electrophysiological action potential or spike time.
- Autocorrelation describes temporal structure within one trace. It is not pairwise functional connectivity and cannot establish causality.
- The current baseline estimator leaves a large positive residual mean and a non-positive baseline for most samples. Do not use these outputs to calibrate neuron firing-rate or synaptic parameters.
- Do not pool these ROIs as a homogeneous cell class. The mask IDs are ROI identifiers, not validated cell-type labels.
- The next analysis should inspect raw traces and acquisition metadata for drift, saturation/clipping, motion/neuropil artifacts, and long positive excursions; compare alternative baseline estimators and robust detrending; then assess event stability. Any deconvolution or spike inference must be a separately validated stage.
- Keep measured fluorescence, derived fluorescence events, inferred spikes, and model-generated activity as distinct data types.

**Conclusion:** batch acquisition and integrity validation succeeded for all three ROIs. The fixed descriptive analysis is complete, but the new signals exhibit substantially larger amplitude variability and autocorrelation than the earlier pilot traces, while dF/F remains invalid under the current baseline. This is sufficient to prioritize signal-quality investigation, not to change model dynamics or learning parameters.
