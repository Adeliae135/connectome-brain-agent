# MICrONS Six-ROI Fluorescence Signal QC — Session 4 / Scan 7

**Source dataset:** DANDI:000402, subject `sub-17797`, session 4 / scan 7 / field 4  
**ROIs:** masks 485, 766, 1136, 1126, 874, 150  
**Input:** six existing 40,000-sample ROI NPZ artifacts; original NPZ files are not copied into Git  
**Analyzer:** `data/empirical/microns/functional_signal_qc.py`  
**Protocol:** 30-second local P20 baseline; 5-minute block summaries; robust MAD; 0.5-second refractory interval

## 1. Purpose and scope

This QC pass investigates why masks 1126, 874, and 150 showed much larger raw variability and short-lag autocorrelation than the earlier pilot masks 485, 766, and 1136. It evaluates:

- slow baseline variability across five-minute blocks;
- robust residual location, scale, and skew;
- large positive excursions relative to the robust residual scale;
- unusually large sample-to-sample changes;
- sensitivity of fluorescence-event counts to baseline percentile and threshold;
- a rolling-median baseline as a descriptive alternative.

This is a single-ROI fluorescence QC analysis. It cannot independently identify motion, neuropil contamination, cell identity, camera clipping, spikes, firing rates, or functional connectivity. No model parameters are changed.

## 2. Reproducibility

Run the analyzer against the six downloaded acquisition artifacts:

```bash
python -m data.empirical.microns.functional_signal_qc \
  --input 485 path/to/roi-485.npz \
  --input 766 path/to/roi-766.npz \
  --input 1136 path/to/roi-1136.npz \
  --input 1126 path/to/roi-1126.npz \
  --input 874 path/to/roi-874.npz \
  --input 150 path/to/roi-150.npz \
  --output microns-six-roi-qc.json
```

The script records each NPZ SHA-256 in its JSON output. It validates finite one-dimensional traces and strictly increasing timestamps through the existing analyzer. The source NPZ files are read-only.



### Input NPZ SHA-256

| Mask | Artifact ID | NPZ SHA-256 |
|---:|---:|---|
| 485 | 17471485455 | `afadbbf460876ad043df041a68b711bb9f05ae196bce468ab21d3139eae58df8` |
| 766 | 17474402186 | `18f43c5e9b5bfa2adb8d1d30f42eb85cff70dc5c931a640676d76ba1e26885a4` |
| 1136 | 17478055258 | `7669fbc73cdfa535f01a5346b9c3a39e5b080eed04d21fb0f36d4ae9dd04bd5e` |
| 1126 | 17497518195 | `3fcf1b4055810a36cc4c0f924765a8546a9a662cdc8754227911a7f517fd3c82` |
| 874 | 17497114321 | `d7745481ac761a4b430114db0b92b8857c751a993df20863062d29dd31371152` |
| 150 | 17497057790 | `9abf0d33f74359f3afd205ecac5f0234ad5f851e3ed1ce1ded64bccd762a8a60` |

## 3. Baseline and residual diagnostics

The primary baseline is the existing 30-second local 20th-percentile filter. Five-minute block medians summarize temporal variability; the Theil-Sen slope is a robust linear trend of those block medians. These are descriptive summaries, not proof that the baseline change is instrumental drift.

| Mask | Baseline > 0 | 5-min baseline median range | Theil-Sen baseline slope / min | Residual median | Residual MAD scale | Residual skew |
|---:|---:|---:|---:|---:|---:|---:|
| 485 | 21.24% | 54.76 | -0.308 | 37.31 | 51.86 | 3.573 |
| 766 | 28.78% | 87.67 | +0.261 | 40.00 | 56.61 | 3.253 |
| 1136 | 62.47% | 50.05 | +0.177 | 28.29 | 36.38 | 2.971 |
| 1126 | 33.44% | 211.02 | -0.731 | 64.18 | 99.69 | 2.848 |
| 874 | 39.79% | 182.34 | -1.095 | 68.97 | 113.30 | 2.694 |
| 150 | 28.44% | 453.98 | -0.186 | 68.98 | 108.00 | 2.973 |

The three new ROIs have larger five-minute baseline ranges than the previous three. Their baseline trend slopes differ in magnitude and direction, so a single monotonic-drift explanation is not supported. All six residual distributions are positively skewed and have positive medians; the local P20 baseline does not center the full residual distribution at zero.

## 4. Large excursions and abrupt changes

The excursion fraction is the proportion of residual samples greater than the residual median plus 5 robust MAD scales. This centers the threshold consistently with the MAD definition. The derivative fraction is the proportion of first differences more than 8 robust MAD scales from the median first difference. These thresholds are descriptive flags, not validated artifact classifiers.

| Mask | Residual samples > +5 MAD | Longest consecutive run > +5 MAD | Derivative steps > 8 MAD |
|---:|---:|---:|---:|
| 485 | 3.11% | 6.03 s | 0.058% |
| 766 | 4.19% | 7.78 s | 0.045% |
| 1136 | 1.74% | 6.03 s | 0.025% |
| 1126 | 11.51% | 16.51 s | 0.293% |
| 874 | 10.11% | 13.97 s | 0.320% |
| 150 | 12.74% | 18.74 s | 0.383% |

The new ROIs still show more frequent large positive residual excursions and more large first-difference steps under these fixed, median-centered definitions. The previous draft compared residuals to zero rather than to their median; the values in this revision correct that centering error. This strengthens the case for inspecting raw traces and acquisition context, but does not establish whether the cause is motion, neuropil, ROI segmentation, biological transients, or another source.

## 5. Alternative baseline comparison

A 30-second rolling median was evaluated as a comparison, not selected as a replacement. Its residual median was 0 and its residual positive fraction was close to 50% for all six traces. That centering behavior is expected from a local median and does not demonstrate better biological fidelity: broad or sustained calcium signals can be absorbed into a rolling baseline. Baseline selection therefore remains unresolved and should be checked against raw trace morphology and acquisition metadata.

The existing P20 baseline was non-positive for a substantial fraction of samples in five of six ROIs, so dF/F remains omitted under the repository's strict positive-baseline rule. Mask 1136 had a positive baseline for 62.47% of samples, but still fails the requirement that the baseline be strictly positive over the complete trace.

## 6. Event-count sensitivity

Counts below are fluorescence-event counts, not spike counts. First, threshold sensitivity at P20:

| Mask | 2×MAD | 3×MAD | 4×MAD | 5×MAD |
|---:|---:|---:|---:|---:|
| 485 | 2,120 | 1,093 | 629 | 411 |
| 766 | 2,095 | 1,193 | 732 | 506 |
| 1136 | 2,026 | 870 | 427 | 246 |
| 1126 | 2,151 | 1,624 | 1,301 | 1,070 |
| 874 | 2,153 | 1,605 | 1,225 | 953 |
| 150 | 2,190 | 1,682 | 1,369 | 1,136 |

At 3×MAD, baseline-percentile sensitivity:

| Mask | P10 | P20 | P30 |
|---:|---:|---:|---:|
| 485 | 1,370 | 1,093 | 940 |
| 766 | 1,415 | 1,193 | 1,018 |
| 1136 | 1,171 | 870 | 700 |
| 1126 | 1,761 | 1,624 | 1,481 |
| 874 | 1,711 | 1,605 | 1,428 |
| 150 | 1,808 | 1,682 | 1,541 |

Event counts vary materially with both threshold and baseline percentile. The sensitivity ranges are not confidence intervals and should not be interpreted as uncertainty bounds on firing rate.

## 7. Conclusions and next actions

1. The new three ROIs exhibit larger baseline block variability, positive-excursion occupancy, and derivative outlier fractions than the earlier pilot group under identical descriptive definitions.
2. Baseline percentile filtering leaves positive residual medians and strongly right-skewed residual distributions across all six ROIs.
3. Rolling-median centering is not sufficient evidence to replace the current baseline; it may remove sustained biological components.
4. The current dataset does not contain enough evidence to label excursions as motion, neuropil, clipping, or neural events. Camera bit depth, saturation limits, motion-correction outputs, neuropil traces, ROI masks, and acquisition metadata are needed for those distinctions.
5. Keep dF/F omitted where the baseline is not strictly positive. Do not infer spikes, compare firing rates, or calibrate neural dynamics from these event counts.
6. Next, inspect per-ROI raw trace plots alongside motion-correction and neuropil metadata; if available, compare the ROI fluorescence with its neuropil trace and frame-level motion metrics. Only after this signal-quality review should any separately validated deconvolution or spike-inference stage be considered.

**Bottom line:** the QC pass confirms a real descriptive heterogeneity between the two ROI groups, but does not identify its cause. It supports targeted signal-quality investigation and no change to the Connectome Brain Agent's neuron, synapse, or learning parameters.
