# Fish1 HMI co-parsed directional reconciliation

## Purpose

The output-only HMI observed graph is already verified as an exercise in
bounded unsigned structural transport. The source workbook has two
separate directional contact fields, not two independent specimens.
The existing exact Fish1 aggregate QC reported 6 parsed input rows
with 104 distinct identified directed pairs, 44 parsed output rows
with 1,212 distinct identified directed pairs, and a disclosed overlap
of only 2 observed positive ordered pairs. Those totals cannot tell
how much of the overlap denominator was even co-recorded.

This prospective, descriptive diagnostic asks one narrower question:
within the same worksheet, which **ordered pairs have both relevant
direction fields parsed**, and how do their exact positive pair
multiplicities compare? It is not a new independent validation,
statistical significance test, anatomical completeness claim or
post-hoc attempt to improve the disclosed overlap. A pair's failure to
appear in an export is not evidence of a missing biological connection.

The data source and policy are the official
[Fish1 paper-data page](https://fish1-release.storage.googleapis.com/paper.html),
[data policy](https://fish1-release.storage.googleapis.com/data_policy.html)
and [associated preprint](https://doi.org/10.1101/2025.06.10.658982).
Use only the exact already acquired HMI archive; no CAVE or TEN
acquisition, joins, data publication, or archived code execution.
The same workbook-referenced ID can be compared as a literal exact
identifier, not asserted to be a verified whole neuron or cross-release
segmentation identity.

## Frozen protocol

1. Bind the exact source generation/length/provider MD5/SHA256 with the
   existing Fish1 validator, and its exact implementation and prior
   full QC report with Git blob and SHA-256. Reuse the bounded ZIP,
   nested XLSX and literal contact tuple validation. Limit to 4,096 query
   rows and 100,000 parsed entries per direction, and refuse if either
   co-parsed stratum exceeds 100,000 ordered pairs.
2. Collect separately:
   - output query source ID to first endpoint target ID,
   - input first endpoint source ID to query target ID.
   Keep exact positive integer identity, repeated contact multiplicity
   within each direction, missing versus explicit empty, malformed and
   unknown tuple status. Reject duplicate query records to avoid
   concatenating export rows. Invalid query IDs cannot create edges;
   unknown or malformed endpoints remain unassigned. No summation or
   union of inputs and outputs is used for a model graph.
3. Define the full co-parsed denominator as the Cartesian product of
   query IDs with parsed output fields and query IDs with parsed input
   fields, including self ordered pairs. This is an export-availability
   denominator, **not** a set of anatomically observable pairs or an
   assumption of complete annotations. Keep a stricter, nested
   denominator where both relevant parsed rows contain only identified
   tuples (no unknown/malformed entries; an explicit empty list is
   permitted). Even this strict literal stratum does not establish
   exhaustive anatomical observation.
4. For each eligible ordered pair, report exactly one category:
   both-positive equal multiplicity, both-positive unequal multiplicity,
   output-positive only, input-positive only, or neither positive
   observed. Report each direction's contact totals separately within
   categories and the absolute difference only for both-positive pairs.
   Neither-positive or one-sided observations are not anatomical negatives,
   and unequal multiplicity is not proof of a source error, incomplete
   synapse, or difference in true strength. Do not attempt an individual
   contact/coordinate match.
5. Partition every existing observed positive directed pair in each
   view by the opposite query row's parsed, missing, malformed or unlisted
   state. Verify pair and contact conservation separately, full denominator
   partition, strict category nesting, and known positive overlap.
   Recompute both direction counters with the existing QC function
   and the new collector; both must exactly match the pinned prior
   descriptive QC. No results are used as calibration or a data filter.

All exported results are aggregate-only. The existing output-only graph,
runtime weights, default model, and source remain unchanged. No individual
contact ID, coordinate, inferred E/I polarity, delay, physiological
efficacy or whole-brain network is qualified. No biological negative
evidence follows from unavailable or nonmatching export records.

## Reproduction

Use the private already verified original archive, not a download:

```sh
python -m scripts.fish1_hmi_coparsed_reconciliation --hmi /private/HMI_analysis.zip
python -m pytest tests/test_fish1_hmi_coparsed_reconciliation.py -q
```

An optional `--qc-report` points to the exact pinned prior aggregate QC.
Source pins are frozen in
`data/empirical/fish1_static/hmi_coparsed_reconciliation_protocol.json`.

Nine synthetic CPU tests passed with the exact pinned Fish1 validator.
Tests include full denominator/category accounting, repeated contacts
and unequal positive multiplicities, nested strict stratum, explicit
unknown and missing vs empty semantics, opposite-row availability
partitions, reverse direction exclusion, uint64/self-pair identity,
duplicate rejection and caps, exact prior report/recomputed QC mismatch,
and aggregate-only output. The genuine archive was not accessed by the
diagnostic author; actual findings require a separate authorized private
run. No observed actual result reported in this protocol.
