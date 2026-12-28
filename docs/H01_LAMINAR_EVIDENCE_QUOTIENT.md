# H01 source soma-layer evidence quotient

Status: **public-aggregate structural integration only**, audited main
`ab96882583715d6a64ab287bed8bf6e92ebd5933`. No new H01 raw access,
population-size assignment, neural activity, physiological inference or model
promotion. H01 source attribution: Google Research and Lichtman Laboratory
(Harvard University), [H01 released data](https://h01-release.storage.googleapis.com/data.html),
CC BY 4.0 as recorded in the pinned original aggregate.

## Why a separate adapter is necessary

The earlier [anatomical intake](H01_ANATOMICAL_INTAKE.md) represents 15 anonymous
segmentation vertices whose area, layer, identity and physiology remain unassigned.
The separate [source soma-layer study](H01_DISJOINT_SOMA_LAYERS.md) establishes
observed raw-export directions on two distinct vertex folds from one partial
tissue sample. It does not independently confirm these new directions through
the relationship indexes. The [spatial control](H01_SOMA_SPATIAL_CONTROL.md) failed
the strict matching-coverage criterion; neither distance-adjusted enrichment nor
an anatomical coordinate transform is established.

The current anatomical schema distinguishes L1, L2/3, L4, L5 and L6; its
`LaminarProjectionRule` requires numerical probability, conductance and delay.
The source layer matrix distinguishes L2 from L3. Feeding raw direction counts
to that rule would confuse observations with model parameters. The new opt-in
`h01_laminar_quotient` builds a **read-only evidence view** of layer bins using
the existing `BiologicalCircuitSpec`, not a runnable population model.

## Contract and provenance

Verify the exact byte SHA-256 and Git blob for the published layer, spatial and
prior intake reports, plus the exact schema and compiler Git blobs. The imported
schema must come from the pinned checkout. Input report order does not determine
the two folds; the byte pin rejects unauthorized source rewrites. The source
soma-layer labels and raw directions remain distinct from independently
verified cell identity, location, neurotransmitter identity and physiological
connectivity.

Preserve each original 6×6 pre-row/post-column matrix (directions and site-pair
annotations separately), participant counts, all four coverage categories and
excluded denominators. Apply only the explicit mapping L1→L1, L2→L2/3,
L3→L2/3, L4→L4, L5→L5, L6→L6. Summation into the 5×5 view conserves count
mass, not graph paths, topology or connection probability. Folds A and B stay
separate; unknown endpoint-layer coverage remains unlocalized, not distributed
across guessed layer bins.

A positive coarse bin has a `DERIVED` public aggregate evidence reference.
The typed bucket records have `cell_class="unknown"` because that field is
required by the existing schema; polarity and all region-area, subtype,
projection and model attributes remain unknown or unassigned. The count
ledger is separate from the anatomical spec. No `population_sizes` are
provided, and all connection `synapse_count`, probability, conductance,
delay, synapse class and receptor class fields are `None`. No L1 bucket is
fabricated when its original sample count is zero. No connection is created
for a zero-count bin, which means **not observed in this aggregate**, not a
verified anatomical absence. A same-layer bin is not a neuronal self-loop,
and quotient cycles cannot establish actual recurrent circuits.

No source-specific vertex, coordinate, site ID, inferred physiological
parameter, cross-species assertion or newly acquired raw file is exported.
No whole-cell, cortical area, atlas registration or independent tissue
replication claim follows. Do not merge the H01 segmentation sample with
AAL tractography or BigBrain histology without an independently verified
registration and compatible scale, or with mouse, fly, fish physiology.

## Actual public-aggregate integration

| Evidence count | Fold A | Fold B |
|---|---:|---:|
| Participating segments / unknown layer | 513 / 13 | 486 / 9 |
| Total directions / annotation records | 281 / 291 | 262 / 263 |
| Both endpoint soma layers known | 268 / 278 | 256 / 257 |
| Remaining unknown-layer directions / records | 13 / 13 | 6 / 6 |
| Positive fine layer bins | 16 | 17 |
| Positive quotient bins | 11 | 14 |
| Observed aggregate layer buckets | 4 | 4 |
| Physiological or population-size readiness | blocked | blocked |

The full within-fold denominator remains 543 directions / 554 records.
Known-label matrices retain 524 / 535; the unlocalized coverage remains
19 / 19. Both excluded components (14 / 14 each) and excluded cross-fold
directions (496 / 503) recover the earlier raw-union 1,067 / 1,085 counts.
Cross-fold incident segment counts may overlap within-fold participants and
are not summed into a population count. See the machine-readable report
for all fine and quotient matrices, provenance pins and qualification flags.

The actual existing pure-Python anatomical schema instantiated both
evidence views; all 16 offline CPU tests passed, including independent
quotient summation, source-byte/schema tamper, unknown coverage, label
coarsening, order invariance and promotion refusal. The pinned runtime
compiler requires explicit population sizes and probability, weight,
delay and presynaptic polarity. Torch was unavailable in this local
environment; **no actual compiler or neural simulation was executed**.
The blocked status is a static required-field check plus actual schema
instantiation, not an observed compiler invocation.

## Reproduction (no raw files or GPU)

```sh
python -m unittest discover -s tests -p test_h01_laminar_quotient.py -v
python -m data.microconnectome.h01_laminar_quotient --repo-root .
```

The report is a deterministic transformation of the already published
aggregate only. It is not independent source replay or a new statistical
test. The existing H01 #525/#529 and spatial failure conclusions remain
unchanged. A next functional step requires source-specific region
registration, verified segment/cell correspondence and actual polarity,
efficacy, delay and held-out activity in a separate bounded protocol.
