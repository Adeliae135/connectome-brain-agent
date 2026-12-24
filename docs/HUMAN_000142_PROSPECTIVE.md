# Independent human cortical Patch-seq source (DANDI 000142)

The previous [human L1 count-distribution evaluation](HUMAN_L1_COUNT_DISTRIBUTION_EVALUATION.md)
had only one comparable repeated heldout level in one cell. Broaden the
empirical source pool before further fitting. The published [DANDI 000142
release](https://dandiarchive.org/dandiset/000142/0.211007.1926) identifies
human neocortical Patch-seq, DOI 10.48324/dandi.000142/0.211007.1926,
717 files, 68 reported subjects, 26.8 GB, CC-BY-4.0 and OpenAccess.
This is metadata, not acquired or validated raw data. Follow the
[DANDI terms](https://docs.dandiarchive.org/terms-policies/terms/) and
[license guidance](https://docs.dandiarchive.org/user-guide-sharing/data-licenses/);
attribute source and preserve research-use/privacy limitations.

Predeclare a bounded metadata-only pilot: complete published release
inventory, exact release/species/access/license checks, fixed seed
`20261224-human-patchseq-000142-prospective`, largest eligible NWB within
each distinct source path group, six files maximum, 80 MB each and 240 MB
total. Exclude ID-matched path groups and verify SHA-256 metadata against
all 45 previously acquired human source pins; discard overlaps without
replacement. No donor identity claims across releases. No raw download,
sequence or demographic metadata, and no outcome-based selection.
If fewer than three pins remain, explicitly report insufficient cohort.

After this metadata stage freezes an immutable source manifest, a separate
bounded raw QC experiment can verify exact bytes and SHA-256, paired
current-/voltage-clamp time axes, units, protocol and sample shape before
any fit. Do not assume that L1 labels or the same one-second stimulation
protocol apply; inspect eligibility before any heldout calibration, and
do not pool distinct protocols silently. No model promotion.


## Actual metadata-only selection

[PR #378, run 51565091883](https://github.com/Adeliae135/connectome-brain-agent/actions/runs/51565091883)
passed six tests. All 717 published inventory entries checked; 68 eligible
bounded path groups, no ID-matched path group and no hash overlap with
45 previous pins. Five selected assets total 228,202,999 bytes, no raw
access. The exact immutable metadata-only report is now frozen at
`data/empirical/human_patchseq/000142_cohort.json`.

## Bounded raw source QC

Reproduce the complete metadata selection exactly before reading data.
Use the existing restricted public DANDI/S3 downloader, exact byte/SHA-256
checks, explicit human species and paired source sweep/physical-unit/time
axis validators. Count generic auxiliary TimeSeries without interpreting
them. Record invalid inventories and excluded pairs without treating
them as successes. Count square-wave candidates separately by positive/
negative step and nominal 1-second duration (within 5 ms), without
assuming an authenticated experimental protocol, cell layer, or eligibility
for calibration. No model fitting, no raw data publication. Use independent
public CI with temporary raw files, aggregate-only audit artifact.

```sh
python -m pip install -r requirements-human-patchseq.txt pytest
python -m data.empirical.human_patchseq.raw_000142 --output artifacts/human-000142-raw-qc.json
```


## Actual raw acquisition and quality verification

[PR #379, workflow 51567004094](https://github.com/Adeliae135/connectome-brain-agent/actions/runs/51567004094)
passed 19 tests. All five original NWB files (228,202,999 bytes) passed
exact source hash, size and human clamp inventory checks; nine paired
sweeps were rejected for invalid or oversized shape. The exact aggregate
report is preserved in `data/empirical/human_patchseq/000142_raw_qc.json`.

| Asset prefix | Declared | Valid CC | Valid VC | Rejected | Paired samples | Nominal 1 s neg/pos |
|---|---:|---:|---:|---:|---:|---:|
| 49d7c047 | 105 | 96 | 9 | 0 | 29,716,300 | 6/12 |
| d2aef238 | 66 | 51 | 6 | 9 | 7,607,633 | 5/5 |
| fccb8527 | 138 | 129 | 9 | 0 | 33,931,583 | 33/13 |
| 6646f2ee | 28 | 22 | 6 | 0 | 5,571,500 | 3/6 |
| bf9f8ba6 | 23 | 19 | 4 | 0 | 3,684,000 | 19/0 |
| Total | 360 | 317 | 34 | 9 | 80,511,016 | 66/36 |

Thus 351 valid pairs, 102 waveform shape candidates. Verified human source
acquisition across five releases totals 50 original NWB files, 2,994 valid
pairs and 599,254,057 paired sample positions. This is not a donor census,
model validation, molecular dataset or complete connectome.

## Predeclared held-out model evaluation on this source

Use the already frozen [prospective protocol](HUMAN_L1_COUNT_DISTRIBUTION_EVALUATION.md)
as an engineering test on human neocortical cells, without claiming their
layer or transferring previously fitted L1 parameters. First reproduce
the frozen raw-source accounting exactly, then fit the same passive
negative-step model using locked current levels and identical QC/acceptance
criteria. If passive criteria pass, evaluate the existing voltage-aware
AdEx on eligible locked positive train/heldout levels and the same
deterministic and count-distribution baselines, with unchanged search
ranges, timestep and score weights. Missing levels and quality failures
remain visible, not replaced or optimized on heldout responses. Record
all five cells, including insufficient conditions and negative results.
No model promotion. This is within-cell current-level prediction on a
new source, not independent donor generalization.

```sh
python -m pip install -r requirements-human-patchseq.txt scipy==1.18.1 pytest
python -m data.empirical.human_patchseq.calibrate_000142 --output artifacts/human-000142-calibration.json
```


## Actual held-out calibration

[PR #380, workflow 51568909730](https://github.com/Adeliae135/connectome-brain-agent/actions/runs/51568909730),
35 tests passed, exact frozen source accounting reproduced in all five
files. Passive negative-step criteria passed in three cells; the other
two lacked the required independent levels or quality after locked split.

| Asset prefix | Default / fitted held-out RMSE (mV) | Passive | Active |
|---|---:|---|---|
| 49d7c047 | — | Insufficient quality after split | Not eligible |
| d2aef238 | 5.346 / 0.131 | Pass | Five positive steps outside fixed ≤250 pA scope |
| fccb8527 | 19.934 / 2.628 | Pass | Compared, failed full criteria |
| 6646f2ee | 5.583 / 0.682 | Pass | Compared, failed full criteria |
| bf9f8ba6 | — | Insufficient distinct negative levels | Not eligible |

fccb8527: five training and two heldout sweeps, heldout nominal 20 pA
with observed counts 2 and 1, all deterministic baselines predict zero.
Six suspected zero-flatline-through-recovery sweeps excluded by the
original QC. Voltage-aware AdEx subthreshold RMSE 8.687 mV, default
11.865, frozen-passive LIF 10.013; count MAE 1.5 and event F1 zero for
all. Count distribution CRPS deterministic/ensemble/nearest
1.5/3.3125/1.5; any-event Brier 1/.0625/1. Binary score improves but
count error worsens.

6646f2ee: five training and one heldout sweep, nominal 40 pA observed
zero spikes and all deterministic baselines predict zero. Subthreshold
RMSE 3.978/3.543/1.979 mV (voltage-aware/default/frozen LIF); F1=1
reflects silence, not successful spike timing. CRPS 0/2.125/.5 for
deterministic/ensemble/nearest; Brier 0/.5625/.25. Neither compared
cell met full engineering acceptance criteria; optimizer bounds were
not touched. Only three active heldout sweeps across two cells and one
repeated heldout command level. No model promotion or demonstrated
general calibrated spike timing. The remaining gap motivates broadening
empirical evidence to population and task-aligned human recordings
rather than repeatedly modifying single-cell parameters.
