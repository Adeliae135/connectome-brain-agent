# Fish1 generation-pinned static archive QC

## Scope and source

This is a read-only, bounded parser for two specific public Fish1 zebrafish
analysis archives, not a CAVE crawler or a biological model. The source is
the provider's [paper-data page](https://fish1-release.storage.googleapis.com/paper.html)
and [data policy](https://fish1-release.storage.googleapis.com/data_policy.html).
The policy allows independent scientific analysis with proper citation; it
does not establish a named Creative Commons license for these ZIP files.
Cite the associated preprint [DOI 10.1101/2025.06.10.658982](https://doi.org/10.1101/2025.06.10.658982).
The paper's license is not automatically a license for the archived data.
Keep original archives private and publish only aggregate QC.

The exact generation, byte length, provider MD5 and independently recorded
SHA-256 byte pins are in `data/empirical/fish1_static/frozen_manifest.json`.
The two role-specific pins are also embedded in the script so the CLI refuses
unknown files rather than trusting a changed manifest. The generation is an
acquisition pin, not a proof of the underlying segmentation/materialization
version. The [programmatic schema guide](https://fish1-release.storage.googleapis.com/programmatic.html)
distinguishes stable lore IDs, mutable segmentation root IDs, and voxel frames;
do not assume these static analysis exports match a living CAVE table or a
specific static materialization in the absence of explicit evidence.

## Run locally on already acquired originals

```sh
python scripts/fish1_static_qc.py --ten /path/to/TEN_analysis.zip --hmi /path/to/HMI_analysis.zip
python -m pytest tests/test_fish1_static_qc.py -q
```

The CLI makes no network requests, never refreshes CAVE, and does not extract
or execute archive members. It prints aggregate JSON to standard output.
Use Python 3.9+ and an already available openpyxl; the HMI workbook QC refuses
if openpyxl is absent. The synthetic test suite exercises the workbook path
and therefore also requires openpyxl. No dependency installation, raw download
or workflow dispatch is part of this packet. The synthetic tests generate
their ZIP and minimal OOXML fixtures in memory, including end-to-end fake
archive pins.

## Admission and QC

1. Verify exact file length, MD5 and SHA-256 before opening the ZIP. Each outer
   ZIP and the nested XLSX separately: at most 512 entries, 32 MiB per member,
   64 MiB aggregate expanded bytes, compression ratio at most 200; require
   STORED/DEFLATED, sane exact paths and entry types, no normalized duplicate,
   parent-file collision, absolute/traversal/drive/control/backslash paths,
   encryption, symlink or special entries. Verify streamed size and CRC before
   parsing. These are fixed bounds and refusal is intentional.
2. CSV fields are strings, headers explicit, row width and limits enforced.
   Headerless DMV ID lists include the first numeric line as data. A flat TEN
   whitespace integer sequence accepts optional brackets. Exact uint64
   positive IDs only; float/scientific/negative/zero identities are refused.
   A literal ellipsis causes the entire TEN row to be excluded, not estimated.
   A malformed sequence likewise excludes the whole row. A blank cell is
   missing, not an observed empty list; an explicit bracketed empty list is
   separately counted. A complete synapse list can still contribute its own
   entry count when its paired with-soma field is missing; the row is not
   labeled fully complete. Multiset coverage is descriptive, not a validated
   semantic assertion that both exported lists have the same identity grain.
3. The TEN lores/high-resolution mapping preserves duplicate valid pairs,
   one-to-many and many-to-one conflicts, invalid and zero/out-of-range values
   as invalid rows, rather than creating a bijection or inferring identities.
   Synapse-size rows receive finite nonnegative dimension and endpoint checks
   only; no coordinate units, synapse uniqueness or physiological weight is
   inferred. Category and HMI cached-soma tables are row-count inventory only.
4. The HMI workbook must contain Sheet1 and the exact eight-column header.
   The nested ZIP receives the same caps and CRC checks. XML must be UTF-8;
   DTD/entity declarations, active binary/macro content, external relationship
   targets and non-internal relationship modes are refused. Formula and error
   cells are refused; no formula evaluation or external link is enabled.
   Contact fields are strict bounded literal lists of five-tuples: a restricted
   token grammar and AST validate types without executing expressions. Missing
   field differs from explicit empty list. Endpoints are positive exact
   integer/decimal identities; exact `-` is unknown, and other malformed or
   float IDs are not rounded. The coordinate fields require exact unsigned
   integer/decimal text (zero allowed), no source coordinate-frame inference.
   The fifth field is retained only structurally, never as a strength.
   Excel numeric query IDs larger than 2^53-1 are rejected rather than treating
   spreadsheet serialization as exact uint64 identity.
5. Input/output contact counts, identified directed-pair counts and the pair
   overlap diagnostic are kept separate. Repeated contacts are not deduplicated;
   malformed, unknown, missing and self-contact cases remain explicit. No
   combined direction total or inferred cross-archive root/coordinate join.
   The output contains no raw IDs, coordinates, original annotation strings,
   or individual records.

The result is a bounded structural description of targeted 7-dpf larval
zebrafish analysis exports. The data are not a human or whole-brain circuit.
No conductance, delay, E/I sign, firing behavior, biological validation or
functional model integration follows from contact counts. QC completion is
not integration readiness. Both integration readiness and biological
validation are explicitly negative/unestablished in the output.

## Validation status

This packet was exercised on 14 synthetic CPU tests (Python 3.12, openpyxl
3.1.5), including exact pin mismatch; CRC, traversal, duplicate, symlink,
encryption and cap refusal; integer identity, missing versus empty, fully
excluded ellipsis rows, mapping conflicts, structured tuple AST refusal,
direction separation, strict CSV, valid nested workbook and formula, DTD,
encoded external-relationship refusal; and a complete synthetic two-archive
run. The genuine archives were not accessed by the validator author. Actual
QC is a separate run on the authorized, already acquired originals; this
document does not report real-data outcomes or assert a biological result.
