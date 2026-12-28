# Fish1 TEN source-declared annotation coverage (actual CPU aggregate)

## Scope and provenance

The source is the previously acquired, generation-pinned larval zebrafish
Fish1 TEN analysis archive ([paper-data release](https://fish1-release.storage.googleapis.com/paper.html),
[data policy](https://fish1-release.storage.googleapis.com/data_policy.html),
[associated preprint](https://doi.org/10.1101/2025.06.10.658982)).
The provider policy permits scientific analysis with citation. Do not infer
the archive's license from the paper. The original source bytes remain
owner-private; no source records, raw identifiers, edge tables, coordinates,
per-mask count tables or derived identity digests are redistributed.

The exact [prospective protocol](../data/empirical/fish1_static/ten_annotation_coverage_research_archive/PROTOCOL.json)
was frozen before reading numerical annotation fields. The original archive
is 3,487,626 bytes, object generation 1777086199106112, SHA-256
`fa18e512cdf4eaceb195ae0ee4b9812ec0c85b3a0a20969a085ac38b2da4fe92`.
Input SHA-256 and MD5 were verified before and after the one actual run.
Exact prior [static QC](../data/empirical/fish1_static/actual_structural_qc.json)
and [pair cross-check](FISH1_TEN_PAIR_CROSSCHECK.md) counts replayed as
admission, not new independent anatomical observations.
The [actual public aggregate](../data/empirical/fish1_static/ten_annotation_coverage_actual.json)
is 3,945 bytes, SHA-256
`b96ca2d7873a9c5154682da024c22f4d00981b6ec93c6c7ca93838728eef9877`.
Its selected-member sizes and source-file hashes are provenance only,
not hashes of derived identities or graphs.

The source notebook's static cells explicitly map outgoing query IDs to
presynaptic and outgoing-with-soma IDs to postsynaptic endpoints, its first
four TEN category columns to source-defined ordinal labels, and its two DMV
files to declared ID sets. These six memberships were retained as separate
bits per exact canonical nonzero decimal uint64 ID, including overlaps.
No float coercion, last-wins category assignment, lowres/hires join,
derived Type-IV group, or incoming orientation inference was performed.
The incoming and mapping members were not decoded. The six groups are
source-declared labels, **not validated biological cell classes or brain
regions**.

## Actual annotation and coverage results

All 765 label slots are accounted for: 62 blank, 0 invalid, 703 valid
occurrences. After retaining 66 within-group duplicate excess occurrences,
there are 637 distinct ID/group assignments. Three cross-group extra
assignments belong to three IDs with multiple declared groups; 634 distinct
IDs have at least one exact listed membership. The two independently
implemented parsers, exact membership masks, all 64 internally disjoint
membership categories and the directed count accounting agreed.

The matched-positive denominator preserves all 12,169 directed pairs from
the earlier outgoing view. Their outgoing list multiplicity is 17,720
entries and their separate size-file multiplicity is 17,904 rows.
The size file has 69,029 positive distinct pairs and 83,323 valid rows in
all, including size-only observations; those were not added to the
matched outgoing graph. Counts from the two source views are never summed
as synapses. No new observed edge was created.

The frozen all-or-none disclosure rule required at least 20 distinct
sources **and** targets in each of four broad, disjoint matched-scope
statuses. All four passed the source-run rule. Exact support identities,
support sizes, fine group-mask cells and complementary group marginals
remain unexported.

| Exact source-declared listing status (matched-positive scope) | Directed pairs | Outgoing entries | Size rows |
| --- | ---: | ---: | ---: |
| Both endpoints listed | 1,355 | 1,925 | 1,959 |
| Neither endpoint listed | 7,195 | 10,704 | 10,801 |
| Source only listed | 3,442 | 4,824 | 4,874 |
| Target only listed | 177 | 267 | 270 |
| Total | 12,169 | 17,720 | 17,904 |

Only 1,355/12,169 (11.13%) matched-positive directed pairs have both
endpoints exactly listed; 4,974/12,169 (40.87%) have at least one listed
endpoint. The 7,195 neither-listed pairs (59.13%) demonstrate limited
coverage of these particular label files, **not absent neurons, edges or
cell classes**. No estimate over all neurons or other brain areas follows.
The deliberately missing incoming-orientation cross-check remains
unexecuted. This same-archive descriptive annotation result does not
establish sign, efficacy, latency, cross-release cell identity, physiology,
learning, cognition or human brain reconstruction. No functional model or
runtime default was changed or promoted.

## Audit and reproducibility boundary

The frozen source/test packet passed 15 fabricated tests before one capped
local Dot CPU actual run completed successfully (60 s wall timeout and
512 MiB address-space cap; these are limits, not measured performance).
No new download, archived notebook execution, GPU, external model, or paid
resource was used. The exact
[historical implementation](../data/empirical/fish1_static/ten_annotation_coverage_research_archive/fish1_ten_annotation_coverage.py.txt)
and [fabricated tests](../data/empirical/fish1_static/ten_annotation_coverage_research_archive/test_fish1_ten_annotation_coverage.py.txt)
are archived as inert text, neither installed nor automatically executed.
The only new executable repository check is a portable receipt-only
standard-library regression. It verifies the original artifact bytes,
source/helper pins, exact broad aggregate arithmetic, privacy scope and
nonpromotion flags. It cannot independently recalculate the private
distinct-ID threshold from an aggregate, and does not claim to. It does
not access a source ZIP or rerun the actual experiment.

```sh
python -m unittest discover -s tests -p test_fish1_ten_annotation_coverage_actual.py
```

Further physiological integration requires separately qualified source
identity and measurement evidence. A listing gap must not be filled with
fabricated labels or anatomical or functional assumptions.
