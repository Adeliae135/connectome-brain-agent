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

## Actual prospective inward-current results

[PR #344, workflow 51382124349](https://github.com/Adeliae135/connectome-brain-agent/actions/runs/51382124349),
artifact 17684210721, verified all five pinned NWBs and 223,787,784 bytes.
Twenty-four tests passed. Source pair accounting:

| Asset prefix | Declared | Valid CC | Valid VC | Rejected | Square candidates |
|---|---:|---:|---:|---:|---:|
| 311e3b9c | 78 | 63 | 6 | 9 | 9 |
| d2edf9af | 46 | 38 | 8 | 0 | 28 |
| ea8d4b09 | 96 | 86 | 10 | 0 | 14 |
| 9256b8ba | 115 | 104 | 11 | 0 | 18 |
| 543e4c81 | 56 | 49 | 7 | 0 | 27 |
| Total | 391 | 340 | 42 | 9 | 96 |

The 382 valid pairs contribute 79,631,166 paired sample positions.
Nine pairs failed invalid/oversized sweep-shape validation; 15 positive
candidate responses triggered the narrow suspected zero-flatline
signature (not a definitive diagnosis of recording failure). Four cells
passed passive criteria; 311e3b9c lacked suitable observations after the
locked split. Four cells underwent both active fits with 33 training
and 11 heldout sweeps. None passed all active criteria with either model.

| Asset prefix | Heldout sweeps | Voltage RMSE mV control → inward | Mean count error control → inward | Mean event F1 control → inward |
|---|---:|---:|---:|---:|
| d2edf9af | 5 | 9.831 → 6.677 | 2.5 → 1.5 | .394 → .398 |
| ea8d4b09 | 2 | 13.097 → 11.618 | 5.5 → 4.0 | .100 → .000 |
| 9256b8ba | 2 | 9.292 → 8.525 | .5 → .5 | .500 → .500 |
| 543e4c81 | 2 | 7.289 → 7.289 | 4.5 → 4.5 | .000 → .000 |
| Equal-cell mean (four cells) | 11 | 9.877 → 8.527 | 3.25 → 2.625 | .248 → .225 |

The inward candidate reduced mean voltage RMSE by 13.67%, but did not
improve event timing: all eight spiking heldout sweeps failed the event
F1 requirement for both models. Two silent sweeps passed all per-sweep
criteria in each model. Three inward fits hit a parameter bound, versus
two controls. Three cells improved count error over both default baselines
in each fit family. No parameter is promoted. Across all four raw human
releases, the collected evidence now comprises 34 files, 1,804 valid pairs
and 335,703,023 paired sample positions, not a census of distinct donors.
