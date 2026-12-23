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
