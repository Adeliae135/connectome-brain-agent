# Prospective spike-count distribution evaluation

The [repeat variability diagnostic](HUMAN_L1_REPEAT_VARIABILITY.md)
demonstrated poor repeat spike-time agreement at similar initial
measured conditions, but no exact reduced-input spiking pair. This
motivates measuring predictive distributions, not asserting intrinsic
noise or weakening existing biophysical acceptance criteria.

Predeclare three forecasts for the **number of events during the same
one-second current step**, with the same locked training command
groups and heldout groups used before:
1. Deterministic voltage-aware AdEx (point mass at predicted count).
2. Training residual ensemble: fit the existing voltage-aware model
   only to training levels, record each training count residual
   observed minus fitted. Equal weight per training command group and
   within-group weight per sweep. Translate those residuals by the
   heldout model count, clipping at zero. No new fitted model state or
   randomness; finite weighted empirical distribution. Residuals are
   in-sample and may underestimate uncertainty.
3. Nearest training command: empirical observed count distribution
   among training levels closest to the heldout nominal current
   (ties included; equal weight per level and per sweep within level).

Forecast API accepts heldout command key, sweep identity and model
prediction **only**, never heldout observed count. Score after freezing
forecasts using CRPS = E|X-y| - 0.5 E|X-X'|, and Brier score for
probability of at least one event. The mean-count absolute error
is descriptive. Point-mass CRPS equals ordinary absolute error.
Smaller CRPS/Brier is better. Numeric tests cover exact formula,
normalized nonnegative integer distributions, training-only separation,
tied levels and equal level weighting. Report per-observation scores
and equal-level/cell means; separately report repeated heldout command
groups, if any, without refitting or using another heldout response.
No claims of calibrated spike timing, full conditional joint spike-train
distribution, true irreducibility or model promotion.

New prospective DANDI 000630 0.230915.2257 cohort: complete source
inventory, exclude all 22 prior path groups of four previously acquired
000630 cohorts plus all 39 prior acquired human file IDs/hashes across
releases. Fixed seed `20261223-human-l1-000630-count-distribution-unseen`,
select largest bounded NWB per remaining group, <=80MB each, <=6
files and <=240MB total, minimum three corroborated pins. No waveform
access or outcome-based selection in this stage. In next stage commit
immutable metadata pins, use the prior prospective QC and passive fit,
locked positive-level split, unaltered voltage-aware optimizer and
original timing metrics in parallel; no optimizer when insufficient
data. Distinguish absence of repeated heldout observations from
biological model failure.

## Actual metadata pin and independent raw experiment

[PR #349, workflow 51400405840](https://github.com/Adeliae135/connectome-brain-agent/actions/runs/51400405840),
artifact 17691740481, verified the immutable release inventory (210
files, 53 source path groups) and 31 remaining bounded groups after
excluding all 22 prior L1 groups. Six files, 235,846,113 bytes, selected
at the fixed-seed budget, no ID/hash overlap with all 39 previously
acquired human files and no raw waveform access. Ten tests passed.

The full exact source report is now frozen at
`data/empirical/human_patchseq/l1_count_distribution_cohort.json`.
Require exact metadata reproduction before downloading raw files.
Reuse the prior source inspection, prospective flatline QC,
negative-level passive fit, locked positive train/heldout commands
and existing voltage-aware optimizer. The simulator receives stripped
command, holding and initial-voltage inputs for count predictions;
all heldout forecasts are constructed before any heldout count score.
Retain original deterministic AdEx/LIF comparisons and unchanged
acceptance criteria in parallel. No promotion, no new stochastic neuron
mechanism. Group-level means and explicit repeated-level subset
will be reported even if it is empty. Independent public CI is the first
raw experiment.

```sh
python -m pip install -r requirements-human-patchseq.txt scipy==1.18.1
python -m data.empirical.human_patchseq.l1_count_distribution_experiment --output artifacts/human-l1-count-distribution.json
```

## Actual prospective count-distribution evaluation

[PR #350, workflow 51402708772](https://github.com/Adeliae135/connectome-brain-agent/actions/runs/51402708772),
artifact 17691363544, verified all six pinned files (235,846,113 bytes).
Thirty tests passed. The 588 declared pairs include 397 valid CC and
58 valid VC pairs (455 total, 101,796,269 paired sample positions),
133 rejected pairs (117 nonfinite and 16 invalid/oversized shapes),
228 candidate square pulses and six narrow suspected flatline flags.

| Asset prefix | Declared | Valid CC | Valid VC | Rejected | Square candidates |
|---|---:|---:|---:|---:|---:|
| 9c71d6fc | 41 | 27 | 14 | 0 | 20 |
| a8cf2b9c | 101 | 82 | 19 | 0 | 49 |
| ebd9047f | 86 | 70 | 7 | 9 | 16 |
| be32773a | 104 | 98 | 6 | 0 | 72 |
| 2cd7c3e3 | 110 | 103 | 7 | 0 | 70 |
| c8e7636e | 146 | 17 | 5 | 124 | 1 |

Three passed passive criteria, one failed and two lacked eligible
negative conditions. Two of the three passive-qualified cells had
locked positive groups missing after QC. Only a8cf2b9c could fit (five
training, three heldout sweeps; all three heldout at 30 pA).
Actual counts were 4, 3 and 2. Both deterministic and nearest-command
empirical forecasts predicted zero. Training residual forecast mass
was equal on counts 0, 5, 13 and 17, mean 8.75 and any-event p=.75.

| Method | Count CRPS | Any-event Brier | Mean-count MAE |
|---|---:|---:|---:|
| Deterministic | 3.0 | 1.0 | 3.0 |
| Training residual | 3.5625 | .0625 | 5.75 |
| Nearest command | 3.0 | 1.0 | 3.0 |

Improvement in the binary event score did not translate to a better
count distribution. The deterministic timing F1 was zero and voltage
RMSE 6.754 mV; it failed the existing full acceptance criteria.
One repeated level in one cell is insufficient to establish calibrated
or superior probability predictions. No model promotion. The complete
verified raw evidence from four human releases now totals 45 files,
2,643 valid pairs and 518,743,041 sample positions, not a donor census.
Persist this negative/mixed result; investigate execution efficiency
without weakening biological criteria.
