# Human 000337 within-cell passive membrane calibration

## Source and method

Use the four already acquired and SHA-256 verified public human NWBs
from DANDI 000337 (published 0.260917.2218,
[DOI](https://doi.org/10.48324/dandi.000337/0.260917.2218)).
The exact acquisition pins, licence and association limits are documented
in [additional release verification](HUMAN_PATCHSEQ_ADDITIONAL_RELEASE.md).
No raw clinical or voltage data are redistributed. Re-check the exact
per-file #329 pair inventory before any fitted result; never salvage
invalid pairs by cropping, imputation, or changing the size bounds.

Apply the unchanged [previous exploratory passive fit](HUMAN_PATCHSEQ_PASSIVE_CALIBRATION.md)
to valid square-wave negative current commands. The predeclared
negative milli-pA command levels determine the train/test split:
ordered interior ranks 1,4,... held out, every repeat assigned to one
role before response quality filtering. Require a stable pre-step
baseline (≤2 mV drift), no voltage >= -20 mV in the pre/main/100 ms
recovery, at least two training levels and a retained held-out level.
Never reassign a missing test level. Fit C, gL, EL using bounded robust
optimization of declared native-time training features; score full
native main plus 100 ms recovery at the original sample rates.
The initial voltage and holding current are measured for each trace.
Default comparison C=200 pF, gL=10 nS, EL=-65 mV. Engineering acceptance
requires every predeclared held-out level present, each level at least
10% RMSE improvement and no more than 5 mV RMSE, solver success, no
active parameter bound. Positive steps reserved; threshold crossings
are descriptive, not validated spike counts.

## Actual result, 2026-12-23

All four source inventories reproduced: 393 declared pairs, 259 valid
pairs, 134 rejected, 107 conservative waveform candidates. Of 36
negative and 71 positive candidates, 14 negative sweeps were rejected
on voltage quality (13 suprathreshold, 1 unstable); 22 eligible
negative sweeps: 14 train, 8 held out. Seven held-out levels were locked
across the evaluable cells, six observed, four met the level criterion.
One missing level remained missing. All four cells remain in the report.

| Asset prefix | Negative candidates | Train/hold retained sweeps | Default → fitted held-out level-balanced RMSE (mV) | Cell outcome |
|---|---:|---:|---:|---|
| 1412229e | 6 | 5 / 1 | 35.897260 → 2.422675 | Pass |
| 14a5bb03 | 0 | 0 / 0 | Not estimable | Insufficient distinct levels |
| 608ca70b | 15 | 2 / 3 | 10.795137 → 20.607351 | Fail |
| a68df04e | 15 | 7 / 4 | 20.176486 → 4.158054 | Fail |

* 1412229e: held-out -90 pA 35.897260 → 2.422675 mV, 93.25% improvement,
  one retained test sweep. C=33.862375 pF, gL=2.216403 nS, EL=-69.762981 mV,
  tau=15.278075 ms. Exploratory cell-specific result only.
* 608ca70b: locked -100 pA level missing, -150 pA worsened from 3.665018 to
  39.622835 mV, -40 pA improved 17.925256 → 1.591866 mV. Fit is not accepted.
* a68df04e: improved overall but -90 pA RMSE 5.153912 mV exceeds the
  predeclared 5 mV cap. -30 pA 16.390542 → 3.374782, -15 pA
  14.028990 → 3.945466. Fit is not accepted.
* 14a5bb03 has no conservative eligible square step (not discarded).

The strict result is **1/4 exploratory pass, 2/4 fail, 1/4 insufficient**.
The cells previously contributed to waveform development and cannot be
called independent donor validation. Across 71 positive waveform
candidates, 60 have putative native -20 mV crossings; future active
fits require a separate held-out spike-trace evaluation. No parameters
are promoted or model defaults modified. The prior failed cross-donor
transfer result remains unchanged.

## Reproduction

```sh
python -m pip install -r requirements-human-patchseq.txt scipy==1.18.1
python -m data.empirical.human_patchseq.additional_passive --output artifacts/human-337-passive.json
```

The targeted public CI independently reacquires the exact #329 cohort,
checks all original pair inventories, runs the locked fit, compares
scientific outcomes (including failures) and held-out metrics, and
uploads only the derived report. Passing CI means reproducibility,
not biological validation of every cell.
