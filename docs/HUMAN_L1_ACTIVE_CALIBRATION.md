# Human L1: training-only active AdEx calibration

## Protocol fixed before optimization

Use the same six pinned [DANDI 000630 raw files](HUMAN_L1_RAW_CALIBRATION.md).
Reproduce inventory and passive tests, including both insufficient cells.
For all four previously eligible cells, freeze the per-cell capacitance,
leak conductance and resting potential from the preceding passive fit;
require rederived values within an absolute 1e-5 tolerance. No new
positive-current parameter can alter the passive estimates or partitions.
All qualified repeats stay in the assigned role. Train on 18 cell-specific
positive current levels (20 sweeps); evaluate seven never-optimized
current levels (seven sweeps). There is no resampling of observed event
times, no cross-release subject identity claim, and no patient information
or raw waveform exported.

Use the same fixed 0.1 ms Euler numerical reference and cutoff (-20 mV) as
the [000337 active preflight](HUMAN_000337_ACTIVE_CALIBRATION.md). Fit six
active AdEx parameters with the predetermined seed 20261223, 256 uniform
candidates plus default and one 128-candidate bounded refinement.
Initial voltage and holding current come from the measured pre-pulse
baseline, initial adaptation is zero. Each current level receives equal
weight; repeat errors are averaged within level. The training objective
combines normalized spike count error, half-weighted 100 ms binned event
count error, and half-weighted first-event latency error (50 ms scale,
capped at two; missing event incurs two, both silent incurs zero).
No held-out response enters the objective or parameter selection.

Compare the frozen-passive fitted AdEx to the same passive parameters
with default active AdEx, and with LIF (fixed -50 mV threshold, -65 mV
reset). Require every held-out sweep to meet all criteria:
- spike count absolute error <= max(2, 20% of observed count);
- first-event absolute latency error <=10 ms, or not applicable if both
  observed and predicted counts are zero; one-sided silence fails;
- chronological one-to-one event F1 >=0.5 within 5 ms;
- subthreshold voltage RMSE <=5 mV with >=50% coverage after excluding
  the union of +/-2 ms around observed and predicted spikes.

Require >=10% lower level-balanced mean absolute spike count error
than **both** baselines (strictly positive baseline errors), and no
fit at the search bounds. A failed scientific criterion is a valid
reproducible outcome, not grounds to tune test levels or suppress
the cell. No default/runtime parameter promotion.

## Actual results (2026-12-23)

All six immutable source files reacquired (132,214,663 bytes), 286
valid clamp pairs and 60,279,200 paired sample points reproduced.
The two passive-insufficient cells (12ffcf17 and e100481a) were not
optimized. All four eligible cells were fitted, with all 27 accepted
positive sweeps retained in their original roles.

| Asset | Default → fitted training objective | Heldout count MAE fitted / default AdEx / LIF | Heldout F1 fitted | Heldout fitted voltage RMSE (mV) | Outcome |
|---|---:|---:|---:|---:|---|
| 21709aac | 0.7360 → 0.2979 | 0.667 / 8.333 / 30.667 | 0.455 | 7.605 | Fail |
| 08c455ea | 0.5959 → 0.3275 | 4.000 / 5.000 / 5.000 | 0.000 | 11.769 | Fail |
| 1c443fec | 0.6375 → 0.0676 | 3.500 / 7.000 / 50.500 | 0.163 | 15.415 | Fail (bound) |
| 0f28edea | 1.5249 → 0.4493 | 1.000 / 1.000 / 1.000 | 0.000 | 7.465 | Fail |

| Asset | Heldout current (pA) | Observed → predicted spikes | First-event abs error (ms) | F1 | Voltage RMSE (mV) |
|---|---:|---:|---:|---:|---:|
| 21709aac | 12 | 0 → 0 | N/A | 1.000 | 5.337 |
| 21709aac | 18 | 2 → 1 | 43.40 | 0 | 7.885 |
| 21709aac | 68 | 35 → 36 | 5.60 | 0.366 | 9.593 |
| 08c455ea | 50 | 5 → 1 | 91.56 | 0 | 11.769 |
| 1c443fec | 30 | 5 → 0 | Missing predicted event | 0 | 10.983 |
| 1c443fec | 150 | 39 → 41 | 1.78 | 0.325 | 19.846 |
| 0f28edea | 20 | 1 → 0 | Missing predicted event | 0 | 7.465 |

Count MAE improved against both comparators in **3/4** fitted cells.
All four improved the training objective, but **0/4 cells** and
**0/7 held-out sweeps** passed the full independent-current criterion.
All fitted voltage RMSEs exceed 5 mV despite coverage >=0.69; one
adaptation time constant (1c443fec) reached the lower search bound.
Good count fits therefore do not establish correct spike timing,
voltage trajectories or transferable biological parameters. The
predeclared count/bin/latency objective does not directly penalize
subthreshold voltage error; a subsequent hypothesis should include
training-only voltage and timing fidelity on a newly pinned,
previously unexamined validation cohort. Do not retune on these
seven already-disclosed test levels or promote the fits.

## Reproduce

```sh
python -m pip install -r requirements-human-patchseq.txt scipy==1.18.1
python -m data.empirical.human_patchseq.l1_active_calibration --output artifacts/human-l1-raw.json
```

The existing raw-cohort workflow now runs the joint raw/passive/active
evaluation once on the same six assets and checks the prior outcomes
as well as the new active results. This is an exploratory within-cell
experiment, not an independent donor transfer or validated human
cortex model. Point-neuron resets approximate events, not biological
spike shape.
