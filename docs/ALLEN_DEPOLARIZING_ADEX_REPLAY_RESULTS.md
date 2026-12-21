# Allen Depolarizing AdEx Replay Results

## Experiment

This report summarizes the first depolarizing Long Square replay using the
merged `evaluation.allen_adex_depolarizing_replay` procedure and the acquired
Allen mouse VISp pilot.

The two conditions use the same AdEx equations, spike cutoff (-20 mV),
reset (-65 mV), adaptation parameters, initial measured baseline, median
recorded current step, and approximately 0.1 ms integration interval. Only
the passive parameters differ:

- Default: generic repository AdEx passive parameters.
- Passive-calibrated: per-specimen resting potential, leak conductance, and
  capacitance estimated from hyperpolarizing sweeps.

Adaptation is enabled with the same generic values in both conditions:
(a=2) nS, (	au_w=100) ms, and (b=20) pA. This is a baseline replay,
not a fit.

## Held-out depolarizing results

The table reports mean absolute spike-count error and mean subthreshold
voltage RMSE across held-out current-level sweeps. Subthreshold RMSE masks
the fixed window around measured and predicted spikes.

| Specimen | Partition | Sweeps | Default count error | Passive-calibrated count error | Default subthreshold RMSE | Passive-calibrated subthreshold RMSE |
|---|---|---:|---:|---:|---:|---:|
| Sst 322536988 | Validation | 1 | 1.00 | 1.00 | 16.25 mV | 26.33 mV |
| Sst 322536988 | Test | 1 | 26.00 | 26.00 | 10.84 mV | 18.84 mV |
| Pvalb 478058328 | Validation | 2 | 17.50 | 23.00 | 3.60 mV | 6.52 mV |
| Pvalb 478058328 | Test | 2 | 26.50 | 36.00 | 4.37 mV | 7.23 mV |
| Rbp4 488380827 | Validation | 4 | 26.50 | 7.00 | 9.83 mV | 6.17 mV |
| Rbp4 488380827 | Test | 3 | 22.33 | 3.67 | 9.06 mV | 5.63 mV |
| Vip 565191603 | — | 0 | — | — | — | insufficient passive fit |

The passive-calibrated condition improves the held-out depolarizing replay for
the Rbp4 specimen, but worsens these aggregate metrics for Sst and Pvalb.
The passive-only correction therefore does **not** generalize uniformly from
hyperpolarizing to depolarizing responses.

## Diagnostic observations

- **Sst:** the model misses observed spiking on the held-out depolarizing
  sweeps. The generic exponential threshold is too difficult to reach under
  the current passive/threshold combination.
- **Pvalb:** the generic model underpredicts firing; the passive-calibrated
  condition underpredicts it further. Threshold excitability needs calibration.
- **Rbp4:** passive calibration reduces large default over-firing, but the
  model still overpredicts spike counts on the stronger held-out current
  steps. Adaptation and reset dynamics remain mismatched.
- **Vip:** skipped because the current passive pilot has fewer than five
  eligible hyperpolarizing current levels.

These are per-specimen diagnostics. They do not establish cell-class
properties.

## Consequence for the AdEx calibration strategy

The experiment demonstrates why fitting only (E_L), (g_L), and (C) is
insufficient. The next stage must keep those passive parameters fixed and fit
the remaining AdEx dynamics against depolarizing training sweeps:

1. Fit exponential threshold (V_T) and slope factor (Delta_T) against
   spike onset, first-spike latency, and near-threshold responses.
2. Fit reset potential (V_{reset}) against post-spike voltage recovery.
3. Fit adaptation coupling (a), time constant (	au_w), and
   spike-triggered adaptation (b) against ISI structure and frequency
   adaptation.
4. Evaluate the resulting parameter set on held-out current levels without
   refitting.
5. Keep each specimen's parameters separate. Do not average them into a
   single cell-class profile.

Use derivative-free or local numerical optimization on the forward model;
do not introduce backpropagation through discrete spike events. Report each
metric separately so a better f-I curve cannot conceal poor spike timing or
subthreshold dynamics.

## Limitations

- Validation/test contain only one to four current-level sweeps per specimen.
- The current-level holdouts are within the same cell, not independent-cell
  generalization.
- The point-neuron model does not reproduce the action-potential waveform;
  spike-adjacent samples are excluded from voltage RMSE.
- The spike cutoff is fixed at -20 mV to match the measurement detector.
- Passive candidates come from hyperpolarizing sweeps and may not capture
  voltage-dependent conductances active during depolarization.
- The pilot is a selected four-specimen mouse VISp subset, not a probability
  sample, human dataset, or whole-brain dataset.
- No live model parameters or repository defaults are changed.

## Licensing

The acquisition manifests record Allen Institute terms as noncommercial
research only unless written permission is obtained. Do not use the recordings
or derived parameters commercially without the required written permission.
