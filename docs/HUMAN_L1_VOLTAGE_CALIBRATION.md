# Human L1: voltage-aware objective on a separate cohort

## Locked experiment

Previous [active fit](HUMAN_L1_ACTIVE_CALIBRATION.md) improved counts in
three of four eligible cells, but none met the voltage and timing
criteria. This follow-up tests a revised objective against the original
count/bin/latency objective with a newly selected set of real data.
It is not a retune on the seven old heldout conditions.

Use the same exact published [DANDI 000630 release](https://doi.org/10.48324/dandi.000630/0.230915.2257)
(CC-BY-4.0), exclude all subject-path groups containing any of the
six prior pinned assets, and rank remaining groups by SHA-256 of
`20261223-human-l1-000630-voltage-independent:<group>`.
Choose smallest NWB per group <=80MB, up to six and 240MB total.
Metadata-only selection, provider SHA-256 and size pins are saved in
`l1_voltage_cohort.json` before waveform inspection. This guarantees
disjoint public path groups in this release, not identity or independence
across datasets. No participant identifiers, demographics or raw traces
are exported.

Keep source clamp checks, negative split/passive fitting, positive
current range and grouped train/heldout rules unchanged. Both fits use
the same negative-training-only passive estimate and same accepted
positive training sweeps. No missing heldout or training level is
reallocated, no passive-ineligible cell is optimized. Require >=50%
fixed training voltage coverage for every training sweep or report
the cell insufficient for this comparison.

Original objective: count error plus half-weighted binned count and
first-event error. New objective adds 0.5 * voltage RMSE/5 mV and
0.5 * first-event absolute latency/10 ms (capped at five; one-sided
missing event incurs five, both silent zero). Voltage is sampled on
a fixed 1 ms lattice from the same 0.1 ms Euler simulation and native
voltage interpolation; mask +/-2 ms around **observed** events only
during training, so predicted spikes cannot hide trajectory errors.
All repeats averaged within current level. For each objective use the
same seed, search bounds, 256 global and 128 local candidates, no
test-dependent search expansion. Batch recording capped to a 64 MB
target per voltage trace array; batching changes no equations.
Both parameter sets selected before either test comparison is run.

Evaluate all heldout sweeps with the unchanged original native
timing, voltage coverage, count, event F1, voltage RMSE, baseline
count gain and bound criteria. Compare both to default AdEx and LIF.
Scientific failures remain visible and never promote parameters.

## Actual results (2026-12-23)

Reacquired six new immutable NWBs, 146,304,821 bytes, 292 declared
clamp pairs, 278 valid (212 CC, 66 VC), 14 rejected invalid/oversized
pairs, 56,825,650 paired native sample points, 79 square candidates.
Four of six passive fits passed, two lacked locked negative quality
tests (67b6d81d, b60796ec). One passive pass (48b78ecb) lacked valid
positive training levels 100 and 180 pA, so it was not optimized.
Three remaining cells have a direct paired comparison: 15 training
sweeps over 12 different cell-specific current levels; five heldout
sweeps over four cell-specific levels (two repeats at 40 pA).

| Asset | Count-only → voltage-aware heldout RMSE (mV) | Count MAE, count-only → voltage-aware | Event F1, count-only → voltage-aware | Full criteria |
|---|---:|---:|---:|---|
| e140f25f | 40.815 → 35.089 | 3 → 3 | 0 → 0 | Both fail |
| c8557b91 | 15.198 → 10.712 | 1 → 3 | 0.034 → 0.087 | Both fail |
| a8da4540 | 12.242 → 9.090 | 3 → 5 | 0 → 0 | Both fail |

Across the three directly comparable cells, mean voltage RMSE (equal
cell weighting) decreases from 22.752 to 18.297 mV (19.6%).
The new objective reduces voltage error in each cell versus the
count-only fit, but its count MAE is worse in two and unchanged in
one, F1 improves in only one, and all five heldout sweeps still fail
the joint criteria for both models. It does not establish improvement
over the simpler default model: the voltage-aware fit has lower
RMSE than default AdEx in only one cell, and lower than LIF in zero.
The count-only fit hits one bound; voltage-aware fits hit none.

| Asset / heldout level | Observed count | Count-only | Voltage-aware |
|---|---:|---:|---:|
| e140f25f / 40 pA repeat 1 | 2 | 6 | 0 |
| e140f25f / 40 pA repeat 2 | 4 | 6 | 0 |
| c8557b91 / 20 pA | 1 | 0 | 0 |
| c8557b91 / 60 pA | 14 | 15 | 9 |
| a8da4540 / 30 pA | 5 | 2 | 0 |

The particularly large e140f25f voltage errors and one-sided silence
need protocol/waveform diagnostics before a substantially changed
biophysical hypothesis (for example, plateau or adaptation dynamics)
is tested on yet another unseen cohort. Do not use these disclosed
heldout traces to tune a candidate and then call them independent.
No parameter or model promotion. All six source outcomes, both fits
and baseline results remain in the derived report.

## Reproduce

```sh
python -m pip install -r requirements-human-patchseq.txt scipy==1.18.1
python -m data.empirical.human_patchseq.l1_voltage_calibration --output artifacts/human-l1-voltage.json
```

### Numerical reproducibility

The independent Linux CI and Dot cloud runs selected exactly the same
six active parameter vectors, predicted counts and first-event timing.
Passive fits differed by less than 0.000001 in any parameter.
The c8557b91 voltage-aware training objective differed by 0.000285
(unitless; 2.616608 versus 2.616893), consistent with floating-point
sensitivity around a discrete reset; heldout voltage RMSE differed by
only 0.0000041 mV. The CI reproducibility tolerance for the voltage-aware
*training objective* is thus 0.0005 absolute while passive and heldout
aggregate tolerances remain 0.00001. The selected active parameters,
heldout count, latency and coverage are separately pinned exactly.
No scientific acceptance threshold, search, data partition or model
parameter was altered.
