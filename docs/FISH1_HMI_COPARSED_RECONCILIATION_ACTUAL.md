# Fish1 HMI co-parsed reconciliation: actual diagnostic

## Exact source and receipt

Executed against the same already acquired HMI static analysis archive,
generation 1778524806228774, 1,467,376 bytes, SHA-256
`5507d2d32e0a111faf8a07ab69edb33f8325f4a1bbc3c74ddd5fb33f6383feca`.
The predeclared diagnostic source is
`scripts/fish1_hmi_coparsed_reconciliation.py` (Git blob
`799eb0f32fd58fe35e923d605702945c83aec74c`).
The prior actual Fish1 QC receipt (blob
`ff87dd8a75ee0f41ade746c8d396b50fcabfb633`) was exactly recomputed
before this analysis. Source and output graph remain unchanged.
The actual aggregate receipt is
`data/empirical/fish1_static/hmi_coparsed_reconciliation_actual.json`,
5,785 bytes, SHA-256
`69a9016938a4ab37281f48becd7c2b19ae7cd82c031628fcd37f93964c5cf6fa`,
Git blob `fc987643c3938605d7bb258e11a87efec756d861`.
No raw data or identifiers are published.

## Actual export availability and literal positive comparison

The 44 parsed output-source rows and 6 parsed input-target rows
give **264 co-parsed ordered pairs**, including 4 self pairs
(none with a positive observation). This Cartesian-product denominator
is about export record availability only, not exhaustive anatomical
observation.

| Positive-observation category | Ordered pairs | Output contact entries | Input contact entries |
|---|---:|---:|---:|
| Both positive, equal literal multiplicity | 2 | 3 | 3 |
| Both positive, unequal literal multiplicity | 0 | 0 | 0 |
| Output positive only | 2 | 2 | 0 |
| Input positive only | 1 | 0 | 1 |
| Neither positive observed | 259 | 0 | 0 |

Both-positive overlap of 2 was already disclosed before this
diagnostic; the equal positive pair multiplicity is a new
same-workbook consistency observation (three contact entries in each
view, retained separately), not individual synapse identity or an
independent replication. Neither-positive and one-sided categories
are not evidence of an anatomically absent connection.

Most existing positive observations had no parsed counterpart row:

| Direction view | All positive directed pairs | Counterpart parsed | Counterpart missing |
|---|---:|---:|---:|
| Input | 104 | 3 (4 contact entries) | 101 (133 contact entries) |
| Output | 1,212 | 4 (5 contact entries) | 1,208 (1,504 contact entries) |

No positive pair in either view had a malformed or unlisted counterpart
query row here. The direction totals are never summed or combined.

**Strict stratum was empty: 0 eligible output-source rows × 0 eligible
input-target rows = 0 co-parsed ordered pairs.** Every parsed
direction row had an unknown or malformed tuple. Therefore there is
no strict all-identified-literal comparison, no stronger confidence
qualification, and no negative anatomical evidence. The full stratum's
small equal-positive result cannot remedy that source coverage gap.

## Qualification

This is one partial larval zebrafish workbook, not independent
anatomical confirmation, verified complete neurons, a shared
segmentation/materialization version, or the human connectome. No
individual synapse or coordinate identity match, physiological sign,
efficacy, delay, functional model integration or biological validation
is established. No input/output graph union, TEN/HMI join or default
runtime modification occurred.

The nine synthetic tests of the diagnostic passed before the actual
run. An additional exact aggregate-only receipt guard,
`tests/test_fish1_hmi_coparsed_actual_report.py`, passed three tests
against this actual report: byte binding, denominator/category/contact
conservation, strict empty stratum, opposite-row missingness, and
mutation/nonpromotion refusal. This is receipt verification, not a
second independent measurement.
