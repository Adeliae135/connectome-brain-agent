# Exploratory human passive-cell calibration — 2026-12-23

This experiment follows [the pinned human-only DANDI pilot](HUMAN_PATCHSEQ_PILOT.md).
The four source cells were already inspected during protocol development.
This is within-cell, held-out **current-level** evaluation, not
independent donor evidence and not a fitted AdEx spiking model.

## Locked experiment

The main 1 s pulse windows must satisfy the waveform gate in the
acquisition adapter. Group levels by the pulse amplitude rounded to
0.001 pA, before any voltage quality screening, so repeated sweeps at the
same command cannot leak across training/test. Sort distinct negative
levels, hold out interior ranks 1,4,... (zero-indexed); require at least
three distinct levels with at least two negative train levels, reporting
insufficient cells explicitly. Never reassign after rejecting an
unstable pre-step voltage (>2 mV difference between halves of the
100 ms baseline) or suprathreshold voltage (>= -20 mV during the baseline,
main or first 100 ms recovery). In particular, recovery spikes and unstable
activity disqualify a passive approximation, not necessarily the recording
for future active models. All positive levels are reserved for an initial
native-sample threshold-crossing characterization, not passive fitting.

Use a single-compartment passive membrane model
`C dV/dt = -gL(V-EL) + I`, with parameters C (pF), gL (nS), EL (mV),
tau=C/gL (ms). Constant holding and step currents are measured directly
from each command; the previous pulse is not treated as the main
stimulus. Measured initial pre-step voltage sets V0, and training
equilibrium baseline error penalizes a mismatched EL/holding combination.
The analytic solution is continuous at the end of the pulse and
uses holding current during recovery.

Fit bounded C=[10,1000], gL=[0.1,100], EL=[-120,-30] by robust
least squares on declared physical-time samples nearest native times
(0, 0.5, 1, 2, 5, 10, 20, 50, 100, 200, 500, 900, 999 ms from main
onset and 0, 1, 2, 5, 10, 20, 50, 99 ms from offset) plus equilibrium
baseline error, equal level weighting. No spike signal downsampling,
no target fit using holdout amplitudes. Score **all original native
samples** of the main + 100 ms recovery for each retained sweep.
Use a single engineering baseline C=200 pF, gL=10 nS, EL=-65 mV
(the existing AdEx passive default terms only; both comparisons omit
the exponential and adaptation terms). Exploratory criteria: all
predeclared holdout levels represented, optimizer converges away from
bounds, every level improves native RMSE >=10% over default and RMS
error <=5 mV. These are engineering criteria, not validation of
physiology or a trained production model.

```bash
python -m pip install -r requirements-human-patchseq.txt scipy==1.18.1
python -m data.empirical.human_patchseq.calibrate_passive --output human-passive-report.json
```

The existing Human Patch-seq pilot verification workflow reuses the
same temporary downloaded NWBs for the acquisition and passive
reports; only aggregate findings, level/sample IDs, and estimates
are published, never raw human recordings.

## Actual results

The SHA-pinned four source recordings were rechecked. Python 3.12,
PyNWB 4.3.0, SciPy 1.18.1; the 116 candidate one-second windows comprise
78 negative and 38 positive. The following cell-level results report
insufficient and rejected cases rather than dropping them:

| Asset prefix | Distinct negative levels | Train / heldout retained sweeps | Outcome | C pF / gL nS / EL mV / tau ms |
|---|---:|---:|---|---|
| 118ba028 | 1 | insufficient | 59 suprathreshold windows, 1 unstable baseline (61 negative repetitions at one level) | not fit |
| eb4ca84b | 3 | 2 / 1 | exploratory criteria pass | 37.902 / 3.500 / -58.512 / 10.828 |
| 14ec2338 | 6 | 6 / 3 | exploratory criteria pass | 37.502 / 6.334 / -65.679 / 5.921 |
| 6ffde7c8 | 5 | 1 / 0 | insufficient after locked quality checks (4 suprathreshold) | not fit |

Native-time holdout-level RMSE (mV):

| Cell | Heldout pA | Baseline -> passive fit |
|---|---:|---:|
| eb4ca84b | -70 | 7.479 -> 1.194 |
| 14ec2338 | -90 | 5.562 -> 0.588 |
| 14ec2338 | -30 | 3.360 -> 1.121 |

Thus 2/4 exploratory cells met the criteria, 2/4 were insufficient
under the locked split and quality controls. Positive stimulus windows
showed putative -20 mV threshold crossings in 5/5, 4/6, 10/22, 5/5,
respectively (24/38 windows); these are descriptive counts, not a
validated spike detector or fitted active dynamics. All cells are
reported. No empirical parameters are placed into any live model.

## Predeclaration of independent donor test

The separate `independent_cohort.json` pins three previously unseen
subject-path groups from the same published release. Exclude **all**
four exploratory groups, rank remaining groups by SHA-256 of
`20261223-human-independent-passive:<group>`, smallest NWB <=40 MB,
maximum four distinct groups and <=128 MB total. Only three remaining
groups met the asset cap (64,030,346 bytes), so no larger files or
already examined donors are substituted. Provider metadata and hashes
were inspected; no independent response arrays were acquired or
examined before pinning. Freeze the two exploratory passing estimates,
their arithmetic mean and the default baseline in advance. The future
zero-shot protocol reports every donor, needs >=3 qualified distinct
negative levels, compares the fixed mean candidate with default on every
eligible level using the same native-time error and predeclared criteria;
no refit, target-based parameter selection or model promotion. The two
individual source estimates are separate fixed diagnostic controls. The
mean is an engineering diagnostic, not a cell-type-specific population
parameter. Additional human cohorts and source-verified protocols will
still be required.

The exact local aggregate `exploratory_passive_report.json` is checked in
with SHA-256 `aa2f250818adb1f069d059e6a1cc456c49a641bc5f133b0311443f26502caa61`.
A repeat run on the cached source bytes produced the identical report
hash. Independent validation must consume the frozen estimates from
the predeclared manifest after checking this source report hash, not
reselect better estimates from a later fit.

The [predeclared independent donor evaluation](HUMAN_PATCHSEQ_INDEPENDENT_TRANSFER.md)
was subsequently executed without target fitting. Its negative results
are recorded separately and do not modify these frozen source estimates.
