# Prospective recording quality and a new human Patch-seq cohort

The [L1 waveform diagnosis](HUMAN_L1_WAVEFORM_DIAGNOSTICS.md)
identified a previously accepted 40 pA repeat with a near-zero voltage
excursion spanning the end of the stimulus and recovery. The earlier
cohorts, fitted parameters, and failure outcomes remain immutable.

## Prospective QC signature

On future one-second positive current-clamp trials only, first run the
existing scope and response qualification. Then flag
`suspected_zero_flatline_through_recovery` if all conditions hold:
- preceding 100 ms median voltage below -40 mV;
- final 100 ms of the main pulse and the complete following 100 ms
  recovery window jointly have absolute voltage <=0.05 mV;
- range across both windows <=0.00001 mV.

This intentionally narrow signature targets a likely pinned or
zero-padded acquisition channel. It is not proof of dropout, and does not
exclude a nonzero biological plateau, a variable near-zero response,
transient excursions, or normal recovery. No generic voltage-error
criterion or spike model is allowed to reject an observed waveform.
Earlier QC and historical data remain unchanged. For a future grouped
split, a flagged required level remains missing; do not reassign or
replace it based on model performance. No claim of biological
improvement from retrospective exclusion.

## Metadata-only new cohort

Select from the fixed candidate source DANDI 001625 (human Patch-seq),
which has not previously been downloaded in this project. Require the
most recent explicitly published version at the time of metadata
selection, exact identifier and DOI, OpenAccess, CC-BY-4.0, an exclusively
human taxonomy identifier, and a complete bounded asset inventory
(maximum 500 entries). Rank distinct public subject-path groups by
SHA-256 of `20261223-human-patchseq-001625-prospective:<group>`.
Choose the smallest NWB <=80 MB per group and at most six files in a
240 MB total planned budget. Require at least three groups. Verify
provider SHA-256, exact byte size, encoding and open access, exporting
only the source asset identifiers and immutable pins.

Metadata selection does not download NWB, transcriptomic, clinical, or
demographic data. Distinct path groups within this release do not prove
cross-release donor independence. Commit the resulting exact manifest
before a separate raw-waveform experiment. If the source fails the
requirements, preserve the attempted discovery and do not silently
select a different release. The new biophysical hypothesis and heldout
current-level protocol must be fixed before waveform-based selection.

## Reproduce

```sh
python -m pytest -q tests/test_human_future_recording_qc.py
python -m data.empirical.human_patchseq.discover_future_human_cohort --output artifacts/human-future-cohort.json
```

The discovery workflow uses only DANDI metadata. No raw data or model
optimization is performed in this step.
