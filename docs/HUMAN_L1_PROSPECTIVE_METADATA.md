# Fresh human L1 source groups for the predeclared inward-current test

The [001625 prospective acquisition](HUMAN_PROSPECTIVE_INWARD_CALIBRATION.md)
found insufficient negative current conditions; the
[000636 metadata study](HUMAN_000636_METADATA_SELECTION.md) lacked the
required specimen/session identity crosswalk. Neither tested the active
hypothesis. Use the protocol already observed in the published
[DANDI 000630 release 0.230915.2257](https://doi.org/10.48324/dandi.000630/0.230915.2257)
(210 source files, 53 subject-path groups, human, OpenAccess, CC-BY-4.0).
The previously disclosed original and disjoint L1 cohorts had eight
passive-eligible cells among 12 and seven active comparisons; the
existing active comparisons did not satisfy the full criteria.

Metadata-only selection, before waveform access: verify all three pages
and exact prior 12 source groups from the two previous manifests.
Exclude every file in those groups, then pick the largest NWB within
80 MB in each remaining group (file size is only a proxy for protocol
coverage). Rank groups by SHA-256 with the fixed seed
`20261223-human-l1-000630-prospective-inward-unseen`. At most six files,
240 MB total, minimum three independently pinned files. Validate
provider metadata path, size, open access, encoding and SHA-256;
reject any overlap with the 29 previously acquired human file IDs or
hashes across releases. No replacement based on traces or outcomes.
Group separation does not establish donor independence across releases.

Only public asset pins and aggregate metadata are exported. If sufficient
pins are found, commit them in a separate PR before first waveform access.
Use the exact existing prospective QC, passive negative-current holdout,
active positive-level split, voltage-aware AdEx control and rest-zero
bounded inward-current candidate in the next experiment. No threshold,
parameter bounds, optimization budget or source quality relaxation.
Preserve all failures and do not promote parameters.

```sh
python -m data.empirical.human_patchseq.discover_l1_prospective --output artifacts/human-l1-prospective-metadata.json
```

## Actual metadata result and locked raw experiment

[PR #343, workflow 51379000977](https://github.com/Adeliae135/connectome-brain-agent/actions/runs/51379000977),
artifact 17679879882, verified 210 unique files in the pinned human
release and 53 source path groups. After excluding the 12 prior groups
there were 41 unused bounded groups. The fixed seeded budget selected
five files (223,787,784 bytes), zero hash/ID overlaps; zero raw NWB bytes
were read during metadata selection. Five tests passed.

The complete discovery result is now committed as
`data/empirical/human_patchseq/l1_prospective_inward_cohort.json`.
Before downloading any raw recording, require exact reproduction of
that metadata report, including order, immutable provider SHA-256,
bounded sizes and exclusion policy. Recheck provider hash and bytes for
every file at download and before parsing. Use the same implementation
as the [earlier preregistered inward-current hypothesis](HUMAN_PROSPECTIVE_INWARD_CALIBRATION.md),
including narrow prospective recording QC, frozen passive fit, locked
positive train/heldout command groups, identical control/candidate search
budgets and voltage objective, and acceptance conditions. No change to
simulation, timing, spike detection or model parameter bounds. All files,
source errors, missing levels and fit failures remain in the report.
Only the aggregate report is uploaded, not raw recordings.

```sh
python -m pip install -r requirements-human-patchseq.txt scipy==1.18.1
python -m data.empirical.human_patchseq.l1_prospective_inward --output artifacts/human-l1-prospective-inward.json
```

No empirical claim until the independent raw experiment completes.
