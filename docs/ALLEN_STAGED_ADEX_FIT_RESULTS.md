# Allen Staged AdEx Fit Results

## Experiment

The staged derivative-free fitter was applied to the three specimens with
sufficient passive and depolarizing current-level coverage. The pilot used
`maxiter=8` and `popsize=5` per stage, with the deterministic specimen ID
as the random seed.

The sequence was:

1. Estimate (E_L), (g_L), and (C) from hyperpolarizing training current
   levels.
2. Fit (V_T), (Delta_T), and reset potential with adaptation disabled.
3. Hold threshold parameters fixed and fit reset, adaptation coupling,
   adaptation time constant, and spike-triggered adaptation.
4. Compare the candidate against the passive-calibrated default baseline on
   held-out depolarizing current levels.
5. Select a candidate only if its combined validation objective improves by
   at least 1%.

The test partition was not used for candidate selection.

## Validation-based selection

| Specimen | Train objective: default → candidate | Validation objective: default → candidate | Relative validation improvement | Selection |
|---|---:|---:|---:|---|
| Sst 322536988 | 3.409 → 2.060 | 4.317 → 4.308 | +0.21% | Default retained |
| Pvalb 478058328 | 2.544 → 2.526 | 1.826 → 1.872 | -2.50% | Default retained |
| Rbp4 488380827 | 16.876 → 1.454 | 5.833 → 1.685 | +71.12% | Candidate selected for finer replay |
| Vip 565191603 | — | — | — | Insufficient passive fit |

The Sst candidate improves training but fails the 1% validation threshold.
Pvalb's validation objective becomes worse. Rbp4 shows a substantial
validation improvement and is the only candidate selected for a finer
forward-model replay.

## Test results after selection

The test partition is reported only after the validation-based selection
decision; it does not influence that decision.

| Specimen | Test objective: default → candidate | Relative test improvement |
|---|---:|---:|
| Sst 322536988 | 3.942 → 3.882 | +1.51% |
| Pvalb 478058328 | 1.862 → 1.878 | -0.89% |
| Rbp4 488380827 | 5.818 → 1.097 | +81.15% |

The test result is consistent with the validation decision for all three
specimens. However, each test partition contains only a small number of
current levels from the same cell.

## Raw candidate parameters

All rows below are optimizer outputs. Only the Rbp4 candidate passes the
validation gate.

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
success is not evidence of biological validity; the validation/test metrics
remain the deciding evidence.

A separate Rbp4 exploratory run with `maxiter=20` changed the candidate and
reduced its validation improvement relative to the 8-generation candidate.
This sensitivity reinforces the need for multi-seed stability analysis and
validation-based selection before any parameter is used.

## Interpretation

- The generic AdEx threshold/adaptation settings do not fit all three cells.
- The same optimizer settings do not produce equally useful candidates across
  specimens.
- The current validation gate correctly rejects the weak Sst and Pvalb
  candidates and retains only Rbp4 for a finer replay experiment.
- No candidate was applied to the repository defaults, live neural runtime,
  or online learning rules.
- These are within-cell current-level holdouts, not independent-cell
  generalization.
- The pilot is a selected mouse VISp subset, not a probability sample or
  cell-class population study.

## Next work

1. Re-evaluate the Rbp4 selected candidate through the actual AdEx runtime at
   0.1 ms and smaller time steps; check timestep convergence.
2. Run multiple deterministic seeds and compare candidate stability.
3. Expand the threshold search bounds only when the validation evidence
   supports it; inspect boundary hits rather than blindly widening bounds.
4. Acquire more specimens, especially for Vip, and reserve independent cells
   for a true generalization test.
5. Only after these checks consider creating specimen-specific calibration
   profiles for downstream circuit experiments.

## Licensing

The acquisition manifests record Allen Institute terms as noncommercial
research only unless written permission is obtained. Do not use these data or
derived parameters commercially without the required written permission.
