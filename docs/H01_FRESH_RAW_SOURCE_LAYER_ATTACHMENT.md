# H01 fresh raw-derived source soma-layer attachment

**Actual structural label attachment only.** This result concerns a separately
frozen, fresh 15-segment raw-derived candidate. Its historical #525/#528
component identity has **not** been verified, and no relationship-index cache
was replayed. It is not the A/B fold analysis in
[H01 source soma layers](H01_DISJOINT_SOMA_LAYERS.md) or its
[evidence quotient](H01_LAMINAR_EVIDENCE_QUOTIENT.md): neither prior fold
membership nor overlap is asserted, and no earlier layer matrix was used.

## Source and fixed scope

The exact H01 C3 soma table for release 20210601 was independently byte-verified:
6,258,384 bytes, generation 1634603773378964, SHA-256
`cc38c8670bbeb3d61f58af44a529392111a59196ca0b9e0f74849b0afe1ffaff`.
Source: Google Research and Lichtman Laboratory, Harvard University,
[H01 public release](https://h01-release.storage.googleapis.com/data.html),
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

The preceding raw-only candidate was frozen before accessing the source layer
field. In this separate diagnostic, two independent identity/morphology passes
checked all 49,379 source rows and 45,079 unique equal C3 representations. A
selected representation had to occur uniquely in each of the strict and
manual columns on the same soma row, with an eligible original morphology
label. Any missing, ambiguous, discordant or ineligible identity would
have prevented all layer attachment.

Only after independent identity agreement, the final source layer field was
decoded for the 15 selected rows, with the existing source-label parser and a
separate equivalent normalization check. Empty or unsupported labels would
remain unknown. No unselected layer values or coordinates were interpreted.
No Avro graph scan was conducted during this label-only diagnostic. The
original frozen candidate bytes and directed pairs/multiplicities remained
unchanged; labels are separate source attributes, not added edges.

## Actual result

| Observation | Verified count |
|---|---:|
| Selected segmentation vertices | 15 |
| Unique strict/manual representation on the same source row | 15/15 |
| Missing, ambiguous, discordant or ineligible identity | 0 |
| Layer L1 | 0 |
| Layer L2 | 12 |
| Layer L3 | 3 |
| Layer L4, L5 and L6 | 0 each |
| Unknown source layer | 0 |
| Frozen directed segment pairs | 14 |
| Frozen site-pair annotation records | 14 |
| Both endpoint source layers known | 14 pairs / 14 records |
| One or neither endpoint source layer known | 0 pairs / 0 records |

The two identity passes and layer parsers agreed. Original edge identity and
multiplicity were preserved, with 14 directions and 14 original records after
attachment. This is source layer labeling, not a layer-by-layer connectivity
matrix, measured synaptic weights, a claim of layer preference, or biological
validation. Zero observed labels in such a small selection are not anatomical
absence.

The bounded actual diagnostic completed in 1.611 seconds on one own-cloud CPU
with peak RSS 89,759,744 bytes, under the reserved 60-second / 512-MiB caps.
Six synthetic gate tests passed before actual access; they are software
checks, not independent biological evidence.

## Evidence boundary

The accompanying
[non-identifying aggregate](../data/empirical/h01/h01_fresh_raw_source_layer_attachment_summary.json)
is the public summary of this result. Exact private source identities,
per-slot attributes and any commitments that could reveal them are not
published. The source labels do not establish complete individual cells,
area/atlas registration, presynaptic polarity, synaptic class, conductance,
delay or biological behavior. No cortical model, runtime, anatomical
recurrence claim, or promotion was activated. The original #525/#528
relationship discrepancy and missingness remain unresolved.

The new CPU archive tests verify the public aggregate only, including its
denominators, negative qualification flags and absence of private commitments.
They do not replay the private source or perform a new mapping.
