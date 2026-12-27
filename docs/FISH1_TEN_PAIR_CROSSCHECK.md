# Fish1 TEN outgoing partner / size-table cross-check

## Purpose and provenance

The [Phase 1 roadmap](AGI_ROADMAP.md) requires empirical connectivity with
explicit source scope and provenance, without treating connection observations
as physiological validation. The existing registry marks the Fish1 TEN/HMI
analysis package as acquired/QC-verified but not integrated. This is a new
bounded diagnostic of the **TEN** archive's two exported tables, distinct from
the HMI outgoing topology and HMI same-workbook input/output reconciliation
in #542/#546. It does not address human tissue.

- Base main: `db4d135bd84abddfa68185472618a34664239cf5` (#547).
- Fish1 provider [paper-data release](https://fish1-release.storage.googleapis.com/paper.html),
  [data policy](https://fish1-release.storage.googleapis.com/data_policy.html),
  [programmatic schema guide](https://fish1-release.storage.googleapis.com/programmatic.html),
  associated preprint [10.1101/2025.06.10.658982](https://doi.org/10.1101/2025.06.10.658982).
  The policy permits independent scientific analysis with citation; do not equate
  the paper license with archive license. Keep originals private.
- Existing TEN ZIP, generation `1777086199106112`, 3,487,626 bytes,
  MD5 `d7a4e02a30f9ea60edb809cc2ed730b6`,
  SHA256 `fa18e512cdf4eaceb195ae0ee4b9812ec0c85b3a0a20969a085ac38b2da4fe92`.
  No download, CAVE access, account, or external service.
- The archive author notebook's cells 4, 7 and 11 (zero-based) define the
  outgoing query as presynaptic and the with-soma list as postsynaptic, and
  join on exact directed presynaptic and postsynaptic columns in
  `synapse_sizes.csv`. The README and notebook byte pins are in the protocol
  and actual receipt. Notebook text was inspected as documentation only;
  no archived code was executed. The archive receipt does not establish a
  common materialization version, and no cross-archive identity join is made.

## Analysis protocol

The complete prospective procedure and implementation/test SHA256 hashes
were recorded before the empirical comparison and sent to the coordinating
agent. The protocol JSON is the preserved serialization of that procedure,
not a claim that a separate Git commit existed before local execution.

Only unique exact integral positive uint64 outgoing query IDs whose synapse
and with-soma fields are complete and whose with-soma multiset is a subset of
the full list enter the comparison. Blank is missing, not an empty list;
ellipsis and malformed or non-subset rows are excluded. Duplicate query
identities cause refusal, not implicit merging. Size rows must have both
exact positive uint64 endpoints and finite nonnegative dimensions. No
volume threshold, inferred soma eligibility, coercion, deduplication or
mapping conversion. The row counts remain source-export multiplicities,
not identities of individually matched synapses.

The primary comparison scopes size-table rows to presynaptic IDs with an
eligible outgoing query. The narrower secondary scope also requires a
postsynaptic ID observed somewhere in the eligible with-soma lists.
The size-only set is not a measured negative in the outgoing list:
selection, observation and filtering scope may differ. Both-positive,
outgoing-only and size-only are reported separately. An empty outgoing set
cannot pass positive support; exact pair support does not imply equal row
multiplicity.

Two fixed diagnostics were declared: compare orientation for nonself
outgoing pairs whose target also has an eligible outgoing query, reporting
both, direct-only, reverse-only and neither size support; and cyclically
rename target IDs by +1 in ascending exact observed-ID order, wrapping the
last to first. The latter preserves pair cardinality and total multiplicity
with no fixed points, but can create self-pairs. Reversal may be a genuine
reciprocal connection and the cyclic decoy is not a statistical null,
independent replication or known anatomical absence.

## Actual CPU result

The original ZIP's size, MD5, SHA256, CRC and bounded member directory
passed the existing QC. The 13 frozen synthetic unit tests passed before
the actual CPU comparison. The aggregate receipt contains no raw IDs,
coordinates, cell records or individual pairs.

- 809 outgoing query rows; 720 eligible, 89 missing, no truncated,
  malformed, invalid-query, non-subset or explicit-empty eligible rows.
- Eligible outgoing lists have 17,720 entries over 12,169 directed
  positive pairs, 720 observed sources and 7,072 observed targets.
- Size table: 83,426 rows; 103 invalid post-ID rows excluded,
  83,323 valid rows, 69,029 positive pairs; no invalid pre IDs or dimensions.

| Comparison (distinct positive directed pairs) | Primary source scope | Narrower source + observed target scope |
|---|---:|---:|
| Outgoing positive | 12,169 | 12,169 |
| Size positive | 64,333 | 13,573 |
| Both positive | 12,169 | 12,169 |
| Outgoing only | 0 | 0 |
| Size only | 52,164 | 1,404 |
| Both-positive equal row multiplicity | 12,044 | 12,044 |
| Both-positive higher size multiplicity | 125 | 125 |
| Both-positive higher outgoing multiplicity | 0 | 0 |

All 12,169 outgoing positive pairs have exact-direction size-table support,
but only 12,044/12,169 (98.97%) have equal row multiplicity. On the matched
pairs the outgoing list has 17,720 entries versus 17,904 size rows, a
difference of 184. The excess is **not** a measured number of new contacts.
Primary size-only rows total 60,057; narrower size-only rows total 1,736.
Of 83,323 valid size rows, 5,362 have no eligible query source and 58,321
additional rows are outside the observed target set after primary scoping.

Of 1,448 direction-comparable nonself outgoing pairs, all 1,448 have
direct size support; 69 have reverse support as well. The fixed target
decoy across 7,072 observed targets retained 12,169 pairs and 17,720 entries
but had 1,067 size-supported pairs (versus 12,169 original). The decoy
created 26 self-pairs while the original had none. This is a sanity check
on exact endpoint orientation/identity specificity within these exports,
not a p-value or a biological negative control.

**Conclusion:** same-source positive-pair agreement is complete on the
eligible outgoing subset, but exact row multiplicity agreement is not.
A size-table row cannot automatically become a unique synapse or
synaptic strength. Missing query/target scope and size-only observations
must remain visible rather than filling anatomical negatives. The
tables share one archive and likely upstream provenance; neither
independent replication nor biological validation is established.
No E/I sign, conductivity, delay, plasticity, whole-brain tract,
model/default change, or functional promotion is justified.

## Reproduction

Use the already acquired exact archive, with the pinned helper file
unchanged, from the repository root. Python 3.9+ standard library:

```sh
python -m unittest discover -s tests -p test_fish1_ten_pair_crosscheck.py
python scripts/fish1_ten_pair_crosscheck.py --ten /private/path/TEN_analysis.zip
```

The CLI prints the actual aggregate JSON to stdout and refuses pins,
unsafe ZIPs or ambiguous duplicate query identities. The report deliberately
has no timing measurement or model inference result. It can be compared
byte-for-byte with the committed receipt; no raw archive belongs in Git.
