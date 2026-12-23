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
