# Protocol-targeted acute human interneuron metadata selection

The [001625 prospective trial](HUMAN_PROSPECTIVE_INWARD_CALIBRATION.md)
verified six files but found too few negative command levels. To avoid
another blind size-only cohort, target the acute human interneuron study
[Lee and colleagues, Science, DOI 10.1126/science.adf6484](https://doi.org/10.1126/science.adf6484).
The publication illustrates one-second negative and rheobase-relative
positive current steps; this does not establish any asset's eligibility.

Use only published [DANDI 000636 version 0.241120.0510](https://doi.org/10.48324/dandi.000636/0.241120.0510),
706 files, 109 subjects, human, OpenAccess and CC-BY-4.0. The
[author's metadata table at its immutable commit](https://github.com/AllenInstitute/human_patchseq_gaba/blob/5eb357a1cea246c7c847b5608a8fc7e87ea95b58/data/LeeDalley_manuscript_metadata.csv)
is used solely for research selection (the source repository has distinct
reuse terms). Verify the Git blob SHA-1, then use only specimen_id,
condition, Has_ephys, Cortical_layer. Exact acute/TRUE/layer 1, 2 or 2_3
filters produce one L1 and 52 L2 specimen keys among 778 rows. Do not
export the table, participant identifiers, disease data or any clinical
fields.

Predeclared policy: enumerate all eight immutable release pages, require
unique paths and assets. Use exact numeric BIDS-like session token to
author specimen match only; ambiguous sessions excluded. L1 priority, then
L2 or L2_3 labeled separately. Within each source path group choose largest
NWB no larger than 80 MB (size is only a proxy for protocol coverage);
seed-rank groups and select at most six, total no larger than 240 MB.
Require provider metadata path, size, open access, NWB encoding, SHA-256
and an explicit typed Session identifier equal to the author key. No
unverified mapping, fuzzy match, clinical attribute or outcome-based
selection. Reject overlap by asset ID or hash against 29 prior human
files. If fewer than three corroborated pins remain, report insufficiency
without weakening constraints or fetching raw traces. Separate source
path groups do not prove independent donors.

This step acquires **only release and author metadata**, not the 24.5 GB
archive. The report contains aggregate counts and public asset pins only.
A future PR must commit the immutable selection before any raw waveform
access, then run the existing prospective quality, passive and paired
active model protocol unchanged. No biological performance claim or
production model promotion from discovery.

```sh
python -m data.empirical.human_patchseq.discover_000636 --output artifacts/human-000636-metadata.json
```

## Actual metadata result

[PR #342, workflow 51374863268](https://github.com/Adeliae135/connectome-brain-agent/actions/runs/51374863268),
artifact 17679163204, reproduced the exact pinned author table (778 rows,
1 eligible acute L1 and 52 L2) and DANDI release (706 unique assets,
109 source groups; all paths conforming to the declared pattern).
There were **zero** exact author specimen-to-session path matches,
zero ambiguities and zero selected assets. Twenty-four tests passed.
No raw data was accessed. This is a missing identity crosswalk, not
evidence that the study lacks physiological data or that any model failed.
Leave this release metadata-only; do not infer identity from numerical
IDs, and require authoritative crosswalk evidence before selecting files.
