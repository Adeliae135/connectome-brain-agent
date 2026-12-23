# Allen Independent VISp Replication Results (2026-12-23)

## Data

Acquisition [run 51237373193](https://github.com/Adeliae135/connectome-brain-agent/actions/runs/51237373193), artifact 17623575479 (171,124,036 bytes); characterization and staged fit [run 51239240761](https://github.com/Adeliae135/connectome-brain-agent/actions/runs/51239240761), artifacts 17624091627 and 17623183223. Characterization successfully verified each NPZ hash and paired sweep arrays; both report ZIP hashes checked against GitHub. The source NWB checksums were recorded by acquisition, not independently rehashed here.

| Specimen | Layer/line | Metadata rows | Acquired | Missing NWB epochs | Long Square | First sampled spiking current (pA) |
|---|---|---:|---:|---:|---:|---:|
| 485835016 | 5 Rbp4 | 103 | 97 | 6 | 29 | 160 |
| 514907630 | 4 Vip | 46 | 39 | 7 | 22 | 30 |
| 534141324 | 6a Sst | 63 | 56 | 7 | 29 | 250 |
| 570946690 | 6a Pvalb | 72 | 62 | 10 | 36 | 240 |
| Total | | 284 | 254 | 30 | 116 | |

Together with the prior four specimens (334 acquired sweeps, 102 Long Square), evidence covers eight cells, 588 acquired sweeps and 218 Long Square sweeps. This is not a representative population sample. All recordings are mouse VISp, not human H01.

## Staged AdEx outcomes (maxiter=8, popsize=5)

| Specimen | Validation objective default → candidate | Relative improvement | Selection |
|---|---|---:|---|
| Rbp4 | 2.406 → 2.548 | -5.88% | retain default |
| Vip | 3.960 → 3.948 | +0.31% | retain default |
| Sst | 4.994 → 1.544 | +69.08% | candidate for finer replay only |
| Pvalb | 1.811 → 1.336 | +26.25% | rejected by count/voltage guards |

Sst validation spike-count error 10.00 → 1.67, subthreshold RMSE 8.81 → 6.47 mV, matched spike-time MAE 155.20 → 120.31 ms. But test sweep 40 has two observed spikes and the candidate predicts zero (default predicts 14), so candidate matched timing is undefined, not zero error. The test objective improves 9.39 → 1.68 but this does not justify adoption. No parameters applied.

## Fixed candidate replay

The separately requested numerical diagnostic uses the unchanged acquired data, pinned fit report and provenance SHA-256, and the same validation/test sweep identities. Replay the frozen Sst candidate and its passive-calibrated default at 0.2, 0.1, and 0.05 ms. Require agreement with the original 0.2-ms fit; report observed vs predicted spike counts and matched-timing coverage. Do not reoptimize or select parameters using the test split. A finer timestep can identify numerical effects but cannot establish independent-cell transfer or biological correctness. No model defaults or live state are changed.

Source: Allen Institute for Brain Science, [Allen Cell Types Database](https://celltypes.brain-map.org/), [Terms of Use](https://alleninstitute.org/legal/terms-of-use), [Citation Policy](https://alleninstitute.org/legal/citation-policy). Noncommercial research only; see [cohort provenance](ALLEN_CELL_TYPES_PILOT_WORKFLOW.md).

## Numerical replay results

[Run 51241137222](https://github.com/Adeliae135/connectome-brain-agent/actions/runs/51241137222), artifact 17622999319, ZIP SHA-256 `fa8cb75cfd4481b3405012d8985f62bc31a677772cccf1df1281898ebe5ac4dc`. Frozen original interval reproduced, no optimization or application.

| Interval (ms) | Sst validation candidate objective | Test candidate objective | Test observed/predicted spikes | Test subthreshold RMSE (mV) |
|---:|---:|---:|---|---:|
| 0.2 | 1.5440 | 1.6837 | 2/0 | 3.6743 |
| 0.1 | 1.5499 | 1.6837 | 2/0 | 3.6742 |
| 0.05 | 1.5521 | 1.6837 | 2/0 | 3.6740 |

Missed spiking is stable across these numerical intervals. Lower objective cannot establish a biologically adequate response when timing is undefined.

## Versioned exploratory objective

Preserve the original v1 objective for reproducibility; new fits use v2. The count mismatch term remains. Add a normalized unmatched-count penalty (absolute count difference divided by maximum observed/predicted count, at least one) and, when only one trace spikes, a missing-timing penalty equal to half the stimulus duration in units of 100 ms, capped at 5. The weights are engineering choices based on observation-window support, not fitted to test measurements. Both spiking and nonspiking sweeps remain in the report, and undefined matched timing remains null.

Candidate selection uses validation only; require observed spiking validation evidence, no completely missed observed spiking sweep, and no increase in false-spiking sweeps or decrease in ordinal matched spike coverage relative to the default, in addition to existing metric guards. Frozen replay uses the original report's objective version (legacy if absent).

The same replication cohort has already been examined; the v2 repeat is a **retrospective diagnostic**, not a fresh held-out confirmation. No claimed biological generalization or model promotion is permitted based on this reanalysis. Evaluate on a new independent specimen or predeclared untouched split before any deployment.

## V2 results and predeclared independent-cell transfer

V2 [fit run 51243057292](https://github.com/Adeliae135/connectome-brain-agent/actions/runs/51243057292), artifact 17625482514, ZIP SHA-256 `5e652ff0fdadd3c7a5fb9cdef58848ae61e75cfe7024e07386cd08a7baa2384a`; JSON SHA-256 `1a8d8ac343ace1312b753b5a342779024bf3ee92dbe050326a54436d03c0d413`.

| Specimen | V2 validation default → candidate | Relative improvement | Result |
|---|---|---:|---|
| Rbp4 | 6.406 → 2.087 | 67.43% | timing guard failed (98.17 ms); 21/24 observed spikes ordinal matched vs 0/24 default |
| Vip | 9.960 → 9.943 | 0.18% | retain default; missed observed spiking sweep |
| Sst | 7.242 → 1.839 | 74.60% | selected for diagnostics only; test still 0/2 observed spikes |
| Pvalb | 2.046 → 1.692 | 17.31% | rejected by count, voltage and coverage guards |

These objective values are within v2, not directly comparable to v1 scores. Neither the selected candidate nor the rejected candidates were applied.

### Locked transfer protocol (before target traces are acquired)

Freeze source specimen 534141324's exact v2 candidate and source passive-calibrated default from the SHA-pinned JSON. No target optimization, passive refitting, threshold fitting, or parameter selection. At 0.2 ms using the existing forward evaluator, use only measured stimulus current and pre-stimulus initial voltage as target inputs, with adaptation initialized as in the source evaluator. Evaluate all available Long Square sweeps above 20 pA, not a new train/validation/test split. Compare candidate vs default per target with the v2 objective, count error, voltage RMSE, timing MAE, and spike coverage. Report per-cell metrics, incomplete records and failures; no pooling or dropping unsuccessful cells. A transfer diagnostic meets the predefined comparative metrics only if each target has observed spiking sweeps, candidate improves >=1% on v2 objective, satisfies validation-style metric/coverage guards, and has no fully missed observed spiking sweeps. This is a small transfer experiment, not a live model acceptance gate or evidence of a population parameter.

Select four new specimens from the provider RMA query (Mus musculus, Sst-IRES-Cre, VISp6a, 17 returned). Exclude both previously analyzed Sst specimens 322536988 and 534141324 and their donors; rank remaining IDs by SHA-256 of `20261223:sst-transfer:<id>` ascending. Select the first four, with unique donor IDs and recorded Long Square protocol availability. No target voltage, spike counts, or optimizer outcome used for selection. Record metadata count only, not biological response values.

| Specimen | Donor | Long Square metadata rows |
|---|---:|---:|
| [313862306](https://celltypes.brain-map.org/experiment/electrophysiology/313862306) | 313401532 | 13 |
| [475465708](https://celltypes.brain-map.org/experiment/electrophysiology/475465708) | 475196482 | 16 |
| [480171348](https://celltypes.brain-map.org/experiment/electrophysiology/480171348) | 479695219 | 38 |
| [502382506](https://celltypes.brain-map.org/experiment/electrophysiology/502382506) | 502077360 | 21 |

All four are mouse VISp layer 6a with Sst-IRES-Cre line label; label matching is not proof of identical biological cell types. Acquire using the existing mouse-only workflow, preserving both earlier cohorts as selectable manual options. Evaluate only after source and target provenance are verified. Source and target remain noncommercial research data, not human H01.

### Executable transfer evaluation

Target acquisition [run 51245313524](https://github.com/Adeliae135/connectome-brain-agent/actions/runs/51245313524) succeeded, artifact 17626537056 (185,574,516 bytes), GitHub ZIP digest `617f8bc12715363dfd84886a520647fe05deb5b2796d1d7e9ad3fc44a72ad520`. Individual target NPZ integrity and donor/region/line metadata are verified during the next diagnostic.

The explicit `transfer_request.json` pins the acquisition run, original v2 report run and JSON hash. The dedicated read-only workflow triggers only on this request's change. It uses the same forward evaluator and metric guards, does not refit anything, and includes all qualifying sweeps grouped by sample count so longer traces are not truncated. It records all four target results even when comparative evidence fails or eligible sweeps are absent; an integrity failure stops the run. Only diagnostic JSON is uploaded.

## Independent zero-shot transfer results

[Run 51246573096](https://github.com/Adeliae135/connectome-brain-agent/actions/runs/51246573096), artifact 17625869207, ZIP SHA-256 `7b927fd7634638d67eae70fd7a4029bf4e9bb26921034313159552ef0f41292e`; JSON SHA-256 `f941d4e02abc1470519dde879f8618467cf26df4cc2baba95ba398b7d9bf4765`. All four target donor/area/line/layer checks, NPZ hashes and sweep arrays passed. Source NWB hashes were recorded for all four. No retraining, no parameter application.

| Target | Acquired / Long Square / evaluated | V2 objective default → candidate | Observed / ordinal matched (default → candidate) | Comparative pass |
|---|---|---|---|---|
| 313862306 | 92 / 13 / 6 | 10.019 → 9.993 | 182 / 0 → 0 | No |
| 475465708 | 34 / 16 / 9 | 7.900 → 7.869 | 201 / 0 → 0 | No |
| 480171348 | 74 / 38 / 32 | 56.993 → 27.042 | 740 / 391 → 296 | No |
| 502382506 | 64 / 21 / 14 | 6.645 → 6.951 | 235 / 1 → 0 | No |

Total: 264 acquired, 88 Long Square, 61 depolarizing evaluated, 22 metadata-only missing NWB epochs. Twelve cells and 852 valid sweeps overall (306 Long Square). **0/4 met the predefined comparative metrics.** The source Sst candidate does not transfer as a single full parameter set to this small cohort. The source default itself missed many spikes. This is evidence of limitations, not a claim about all Sst cells.

### Retrospective passive-property ablation

Before adjusting spike dynamics further, isolate the effect of cell-specific passive properties. Reuse the pinned source fit and target cohort plus the pinned independent transfer report. Re-estimate only C, gL and EL from target hyperpolarizing **training current levels** using the existing passive estimator; no depolarizing target fitting. Substitute those same three values into the source default and candidate while keeping all other parameters frozen. Compare against the original zero-shot diagnostic using the exact same depolarizing sweep IDs. Report every cell including insufficient or invalid passive fits; no promotion, no parameter application. Because target responses have already been examined, **this is a retrospective ablation, not independent transfer or a fresh held-out validation**. The existing transfer workflow supports an explicit `passive_ablation` request to run this diagnostic only.

### Passive-property ablation results

[Run 51248213359](https://github.com/Adeliae135/connectome-brain-agent/actions/runs/51248213359), artifact 17627637148, ZIP SHA-256 `0a02154b5b8c16dd42962dee06d670323d8139e7618febe6d890881e54210f90`. No positive-current optimization or model application.

| Target | Target C (pF) / gL (nS) / EL (mV) | Source default ordinal matches → target-passive default | Source candidate ordinal matches → target-passive candidate |
|---|---|---|---|
| 313862306 | 63.71 / 4.04 / -72.72 | 0 → 27 of 182 | 0 → 4 of 182 |
| 475465708 | 98.52 / 6.08 / -72.66 | 0 → 15 of 201 | 0 → 0 of 201 |
| 480171348 | insufficient training levels | not evaluated | not evaluated |
| 502382506 | 83.42 / 5.32 / -72.69 | 1 → 73 of 235 | 0 → 14 of 235 |

Passive estimates differ across cells despite matching line and layer. The source default improves with target passive calibration in every evaluable cell, but all still miss observed spiking sweeps; the transferred spike candidate matches fewer spikes than the target-passive default in all three. Retain heterogeneous cell-model capability as an engineering requirement rather than treating these candidate values as validated population parameters. No empirical fit is inserted into the runtime.
