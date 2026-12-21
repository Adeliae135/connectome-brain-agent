# Allen Passive Membrane Calibration Pilot Results

## Scope

This report records the first passive RC parameter estimates produced by
`evaluation.allen_passive_calibration` from the acquired Allen mouse VISp
Long Square sweeps.

The estimator:
- Uses hyperpolarizing sweeps with measured injected current below -20 pA.
- Uses the 200 ms immediately before the stimulus for baseline.
- Fits the first 200 ms after stimulus onset to estimate membrane time constant.
- Estimates leak conductance from the current-to-steady-state voltage slope.
- Derives effective capacitance as (C = g_L \tau_m).
- Keeps repeated sweeps at one current level in the same task-specific
  train/validation/test partition.
- Does not apply candidate parameters to `AdExParameters`.

## Candidate estimates

| Specimen | Train / validation / test current levels | Resting potential | Leak conductance | Input resistance | Time constant | Capacitance |
|---|---:|---:|---:|---:|---:|---:|
| Sst 322536988 | 3 / 1 / 1 | -78.63 mV | 6.38 nS | 156.8 MΩ | 9.53 ms | 60.8 pF |
| Pvalb 478058328 | 9 / 2 / 2 | -70.69 mV | 12.45 nS | 80.3 MΩ | 4.11 ms | 51.2 pF |
| Rbp4 488380827 | 3 / 1 / 1 | -77.56 mV | 11.96 nS | 83.6 MΩ | 13.60 ms | 162.7 pF |
| Vip 565191603 | insufficient | — | — | — | — | — |

The Vip specimen has only four unique eligible hyperpolarizing current levels.
The current estimator requires at least five levels to reserve training,
validation, and test current levels while retaining at least three training
levels. It correctly refuses to emit a candidate parameter set.

## Held-out passive-RC errors

| Specimen | Train current-voltage R² | Validation steady-state RMSE | Validation transient RMSE | Test steady-state RMSE | Test transient RMSE |
|---|---:|---:|---:|---:|---:|
| Sst 322536988 | 0.9924 | 4.27 mV | 5.84 mV | 3.01 mV | 3.34 mV |
| Pvalb 478058328 | 0.9909 | 2.43 mV | 3.89 mV | 2.31 mV | 3.53 mV |
| Rbp4 488380827 | 0.9997 | 0.84 mV | 1.03 mV | 0.46 mV | 0.49 mV |
| Vip 565191603 | unavailable | unavailable | unavailable | unavailable | unavailable |

Each validation/test current level contains only one or two sweep observations.
These values are diagnostics, not statistically stable estimates of
generalization error. In particular, a high training R² with only three
training levels should not be interpreted as strong evidence of model
adequacy.

## Comparison with the uncalibrated AdEx defaults

The repository's generic `AdExParameters` defaults are:
- (E_L = -65) mV
- (g_L = 10) nS
- (C = 200) pF
- implied passive time constant (C/g_L = 20) ms

The empirical candidates differ materially across individual specimens.
The fitted capacitance ranges from approximately 51 pF to 163 pF, and the
estimated resting potential ranges from approximately -79 mV to -71 mV.
This is evidence against treating the current defaults as a calibrated
parameter set for all four cells. It is not yet evidence that replacing the
defaults will improve spike dynamics or biological fidelity.

## Interpretation and next experiment

1. Preserve parameters per specimen; do not average the three fits into a
   single transgenic-line or cell-class parameter set.
2. Replay validation and test current-clamp traces through the existing
   `AdExNeuron` with both default and candidate passive parameters.
3. Compare full voltage-trace RMSE, onset latency, spike timing, firing rate,
   and adaptation on depolarizing sweeps.
4. Only after this replay, fit the AdEx exponential threshold and adaptation
   parameters. Keep the passive fit fixed initially so that parameter
   identifiability can be evaluated.
5. Acquire additional specimens, especially for the Vip pilot, before making
   cell-class claims.

This stage is offline numerical parameter estimation, not backpropagation
through the neural model. No live model parameters or learning rules were
changed.

## Limitations and licensing

- The estimates are effective single-compartment passive RC approximations.
  Hyperpolarizing responses may contain sag and active conductances.
- Current-level holdouts are within the same recorded cell, not independent
  cell validation.
- The sample is a selected four-specimen mouse VISp pilot, not a probability
  sample, human dataset, or whole-brain dataset.
- The fixed stimulus and fitting windows influence the estimates.
- The Allen Institute terms recorded in the acquisition manifests restrict
  use to noncommercial research unless written permission is obtained.
