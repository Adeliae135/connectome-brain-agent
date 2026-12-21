# Staged AdEx Parameter Fitting from Allen Recordings

This module performs an offline, per-specimen AdEx calibration after the
passive RC stage. It uses a NumPy forward simulator and SciPy
`differential_evolution`; it does not use autograd/backpropagation and never
writes candidate parameters into the live model.

## Run

```bash
python -m evaluation.allen_adex_parameter_fit \
  --input-dir ./allen-mouse-pilot-output \
  --output ./allen-adex-parameter-fit.json \
  --maxiter 8 \
  --popsize 5
```

The optimization is computationally more expensive than descriptive
characterization. Increase `--maxiter` and `--popsize` only after reviewing
the baseline result and validation/test behavior.

## Staged fit

1. Estimate (E_L), (g_L), and (C) from hyperpolarizing sweeps using the
   passive calibration module. These values remain fixed during AdEx fitting.
2. Split positive Long Square current levels deterministically into train,
   validation, and test partitions. Repeated sweeps at the same rounded
   current level remain together.
3. Fit (V_T), (Delta_T), and reset potential with adaptation disabled.
   The objective emphasizes spike count, first-spike latency, spike timing,
   and subthreshold voltage.
4. Hold (V_T) and (Delta_T) fixed and fit reset potential, adaptation
   coupling (a), adaptation time constant (	au_w), and spike-triggered
   adaptation (b).
5. Evaluate the candidate on validation and test current levels without
   further fitting.

The optimizer uses bounded differential evolution with a deterministic
specimen-derived seed. The default search uses 8 generations and population
size 5 per parameter dimension. The returned optimizer success flag only
indicates its stopping condition; validation/test metrics determine whether
the candidate is useful.

## Objective

The objective combines normalized spike-count error, matched spike-time MAE,
first-spike latency error, subthreshold voltage RMSE, ISI coefficient-of-
variation error, and spike-frequency adaptation-index error. Samples within
2 ms of measured or predicted spikes are excluded from subthreshold RMSE
because the point-neuron model does not reproduce the action-potential
waveform.

The weights and bounds are explicit engineering choices, not biological
constants. Inspect the per-sweep report and each metric separately; a lower
combined objective can conceal a poor individual metric.

## Scientific boundaries

- Fits are per recorded specimen, not per transgenic line or cell class.
- Only training current levels are used by the optimizer.
- Validation/test are held-out current levels from the same cell, not
  independent-cell generalization.
- The current pilot has one selected specimen per line label and is too small
  for population claims.
- The optimizer uses a reduced 0.2 ms numerical interval; final candidates
  must be rechecked with the repository's AdEx implementation and finer
  numerical settings.
- Action-potential waveform shape, dendritic compartments, synaptic inputs,
  and network effects are not fitted here.
- Candidate parameters are not automatically applied to `AdExParameters`
  or a running neural model.

This is a parameter-identification experiment, not a change to the online
learning rule. No backpropagation through discrete spike events is introduced.


## Validation-based candidate selection

The fitter now selects a candidate for finer replay only when its combined
validation objective improves by at least 1% relative to the passive-calibrated
default baseline. Otherwise it retains the default threshold/adaptation
parameters. The test partition is never used for selection. This selection is
a recommendation only; `parameters_applied` remains false.


## Metric-level validation guards

A candidate is not selected solely because the combined objective improves.
The validation gate also requires:
- Mean absolute spike-count error does not regress by more than 5%.
- Mean subthreshold voltage RMSE does not regress by more than 5%.
- Matched spike-time MAE does not regress by more than 10% (with a 1 ms
  absolute allowance).
- If the default has no matched spike-time metric, a candidate must have
  spike-time MAE at most 50 ms and improve spike-count error by at least 10%.

If the combined objective improves but any metric guard fails, the status is
`candidate_rejected_by_validation_metric_guard`. The test partition remains
excluded from all selection logic.
