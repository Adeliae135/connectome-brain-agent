# Allen AdEx Passive Replay Results

## Experiment

The merged `evaluation.allen_adex_passive_replay` evaluator was applied to
the acquired Allen mouse VISp Long Square pilot. It compares the generic
AdEx defaults with per-specimen passive candidates estimated only from
training current levels.

Both conditions use the same AdEx equations and numerical integration.
Adaptation coupling and spike-triggered adaptation are disabled in both
conditions to isolate the effect of the passive parameters. The exponential
threshold and reset settings remain unchanged. The measured current step is
represented by its median injected current, and voltage is replayed at
approximately 0.1 ms intervals.

## Held-out voltage replay

| Specimen | Partition | Sweeps | Default AdEx mean RMSE | Passive-calibrated mean RMSE | Change |
|---|---|---:|---:|---:|---:|
| Sst 322536988 | Validation | 1 | 21.93 mV | 4.55 mV | -17.38 mV |
| Sst 322536988 | Test | 1 | 18.84 mV | 3.71 mV | -15.12 mV |
| Pvalb 478058328 | Validation | 2 | 5.99 mV | 3.18 mV | -2.81 mV |
| Pvalb 478058328 | Test | 2 | 6.15 mV | 2.69 mV | -3.46 mV |
| Rbp4 488380827 | Validation | 1 | 11.08 mV | 0.23 mV | -10.85 mV |
| Rbp4 488380827 | Test | 1 | 10.59 mV | 1.32 mV | -9.28 mV |
| Vip 565191603 | — | 0 | — | — | insufficient passive fit |

Across the three specimens with sufficient current levels, the passive
candidate reduced voltage RMSE on all eight held-out sweeps. The Vip specimen
was not replayed because its four eligible hyperpolarizing current levels do
not satisfy the calibration estimator's minimum five-level requirement.

## What this establishes

The generic AdEx passive defaults are not a good passive-response fit for
these three individual cells. Specimen-specific resting potential, leak
conductance, and capacitance materially improve the replay of held-out
hyperpolarizing current steps.

This is a useful positive result for the empirical calibration pipeline:
the measurements do not merely populate metadata; they change the
parameters needed to reproduce recorded voltage responses.

## What this does not establish

- Adaptation was disabled in both replay conditions. This experiment does
  not validate AdEx adaptation parameters.
- Only hyperpolarizing Long Square sweeps were used. It does not validate
  spike threshold, spike shape, firing-rate curves, latency, or adaptation.
- The held-out current levels come from the same recorded cell. This is
  within-cell validation, not independent-cell generalization.
- Validation/test contain only one or two sweeps per specimen. The RMSE
  reductions are descriptive pilot results, not stable population statistics.
- The three successful fits cannot be generalized to their transgenic-line
  labels or to a whole cell class.
- No parameters were written into the repository's AdEx defaults or a live
  model.

## Next calibration stage

1. Keep the fitted passive parameters fixed.
2. Replay depolarizing Long Square sweeps with adaptation enabled.
3. Fit the AdEx exponential threshold parameters against subthreshold
   acceleration and spike onset.
4. Fit adaptation coupling, adaptation time constant, and spike-triggered
   adaptation using train sweeps only.
5. Compare voltage-trace RMSE, spike-time error, firing-rate error, ISI
   distribution, and adaptation on held-out current levels.
6. Acquire additional specimens and create independent-cell holdouts before
   making cell-class claims.

This staged process avoids fitting all AdEx parameters simultaneously when
they can compensate for one another and become poorly identifiable.

## Reproducibility

```bash
python -m evaluation.allen_adex_passive_replay \
  --input-dir ./allen-mouse-pilot-output \
  --output ./allen-adex-passive-replay.json
```

The input directory must contain the derived NPZ and matching manifest for
each specimen from the acquisition artifact. The loader verifies the NPZ
SHA-256 recorded in each manifest.

## Licensing

The acquisition manifests record Allen Institute terms as noncommercial
research only unless written permission is obtained. The recordings and
derived parameters must not be used commercially without the required
written permission and review of applicable terms.
