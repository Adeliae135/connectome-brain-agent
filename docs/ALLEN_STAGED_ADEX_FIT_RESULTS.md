# Allen Staged AdEx Fit Results

## Experiment

The staged derivative-free fitter was applied to the three specimens with
sufficient passive and depolarizing current-level coverage. The pilot used
`maxiter=8` and `popsize=5` per stage, with the deterministic specimen ID
as the random seed.

The sequence was:

1. Estimate passive (E_L), (g_L), and (C) from hyperpolarizing training
   current levels.
2. Fit (V_T), (Delta_T), and reset potential with adaptation disabled.
3. Hold threshold parameters fixed and fit reset, adaptation coupling,
   adaptation time constant, and spike-triggered adaptation.
4. Evaluate the candidate on held-out depolarizing current levels.
5. Apply the validation objective gate and the additional spike-count,
   subthreshold-voltage, and spike-timing guards.

The test partition was not used for candidate selection.

## Combined objective results

| Specimen | Train objective: default → candidate | Validation objective: default → candidate | Relative validation improvement |
|---|---:|---:|---:|
| Sst 322536988 | 3.409 → 2.060 | 4.317 → 4.308 | +0.21% |
| Pvalb 478058328 | 2.544 → 2.526 | 1.826 → 1.872 | -2.50% |
| Rbp4 488380827 | 16.876 → 1.454 | 5.833 → 1.685 | +71.12% |
| Vip 565191603 | — | — | insufficient passive fit |

The combined objective alone would retain the Sst default, retain the Pvalb
default, and appear to select the Rbp4 candidate. However, the Rbp4 result
demonstrates why a single scalar objective is insufficient.

## Metric-level validation guards

| Specimen | Mean spike-count error: default → candidate | Subthreshold RMSE: default → candidate | Matched spike-time MAE: default → candidate | Result |
|---|---:|---:|---:|---|
| Sst | 1.00 → 1.00 | 26.33 → 26.15 mV | unavailable → unavailable | Rejected: objective gain below 1% |
| Pvalb | 23.00 → 22.50 | 6.53 → 7.30 mV | unavailable → 7.91 ms | Rejected: voltage error regresses; count improvement is too small to compensate for absent baseline timing |
| Rbp4 | 7.00 → 1.00 | 6.16 → 2.76 mV | 20.00 → 312.68 ms | Rejected: severe spike-timing regression |

**No candidate currently passes all validation guards.**

The Rbp4 candidate reduced spike-count error and subthreshold voltage error,
but its matched spike-time MAE increased dramatically. Its lower combined
objective concealed a poor temporal fit. The metric-level guard in PR #207
therefore rejects it.

## Rbp4 finer time-step check

The Rbp4 candidate was also replayed at 0.1 ms and 0.05 ms using the same
forward dynamics.

| Partition | Interval | Mean spike-count error | Subthreshold RMSE |
|---|---:|---:|---:|
| Validation | 0.1 ms | 1.00 | 2.7605 mV |
| Validation | 0.05 ms | 1.00 | 2.7614 mV |
| Test | 0.1 ms | 0.67 | 1.9330 mV |
| Test | 0.05 ms | 0.67 | 1.9332 mV |

The passive/subthreshold trace is numerically stable across these two
intervals, but the spike mismatch remains:
- Validation actual/predicted spike counts by sweep: 0/0, 0/0, 2/0, 4/2.
- Test actual/predicted spike counts by sweep: 0/0, 0/0, 2/0.

This is numerical convergence of the replay, not biological validation. The
candidate still fails to reproduce some observed spikes and their timing.

## Raw optimizer candidates

These are exploratory outputs, not accepted biological parameters.

| Specimen | (V_T) | (Delta_T) | (V_{reset}) | (a) | (	au_w) | (b) |
|---|---:|---:|---:|---:|---:|---:|
| Sst | -57.19 mV | 6.80 mV | -58.23 mV | 2.61 nS | 22.69 ms | 0.57 pA |
| Pvalb | -51.75 mV | 6.90 mV | -54.44 mV | 5.49 nS | 451.86 ms | 96.71 pA |
| Rbp4 | -40.17 mV | 0.60 mV | -62.02 mV | 0.09 nS | 387.58 ms | 109.66 pA |

The Rbp4 candidate is close to several search boundaries:
(V_T) is near the upper bound, (Delta_T) near the lower bound, and (a)
near zero. This may indicate an overly narrow search range, parameter
compensation, or insufficient identifiability. It must not be treated as a
final biological parameter estimate.

## Optimizer convergence

The threshold stage reached its generation limit for all three specimens
(`success=false` at `maxiter=8`). The adaptation stage reached its
stopping condition for Pvalb and Rbp4 but not Sst. Optimizer termination
success is not evidence of biological validity.

A separate Rbp4 exploratory run with `maxiter=20` changed the candidate and
reduced its validation improvement relative to the 8-generation candidate.
This sensitivity reinforces the need for multi-seed stability analysis and
metric-level validation.

## Interpretation and next work

- The generic AdEx threshold/adaptation settings do not fit all three cells.
- Passive parameter calibration alone does not solve depolarizing spike
  dynamics.
- A lower combined objective can conceal severe spike-timing errors.
- No candidate is currently suitable for application to a live model or
  specimen profile.
- The next step is to redesign the fit objective and candidate selection so
  spike onset, spike count, ISI structure, adaptation, and subthreshold
  voltage are independently constrained.
- Additional specimens, especially for Vip, and independent-cell holdouts
  are required before making cell-class claims.

No parameters were applied to repository defaults, the live neural runtime,
or online learning rules.

## Licensing

The acquisition manifests record Allen Institute terms as noncommercial
research only unless written permission is obtained. Do not use these data or
derived parameters commercially without the required written permission.
