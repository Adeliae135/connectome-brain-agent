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
