# MICrONS functional signal analysis

```bash
python -m data.empirical.microns.functional_signal_analysis \
  --input microns-functional-roi.npz \
  --output microns-functional-analysis.json
```

The analyzer consumes the NPZ emitted by
`functional_trace_acquisition.py`. It never modifies the source NPZ.

## What it reports

- Strict timestamp and finite-value validation, duration and median sampling rate.
- Raw fluorescence descriptive statistics.
- A local-percentile baseline estimate and residual noise summary.
- Thresholded positive fluorescence excursions with an explicit refractory interval.
- Descriptive temporal autocorrelation after interpolation to the median sampling interval.
- Optional dF/F, only when `--include-dff` is explicitly supplied and the estimated baseline is strictly positive.

## Interpretation constraints

Detected events are **calcium-fluorescence events**, not electrophysiological action
potentials. No deconvolution, spike-train inference, pairwise functional
connectivity, or causal inference is performed. Baseline percentile, window,
threshold, and refractory interval are analysis parameters; perform sensitivity
analysis before using the outputs for model calibration. A single ROI cannot
validate a neuron or circuit model by itself.

Example with explicit dF/F request:

```bash
python -m data.empirical.microns.functional_signal_analysis \
  --input microns-functional-roi.npz \
  --output microns-functional-analysis-dff.json \
  --include-dff
```
