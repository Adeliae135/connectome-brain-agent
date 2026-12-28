# MICrONS six-ROI documentary admissibility audit

## Objective and evidence level

The [roadmap](AGI_ROADMAP.md) and [cortical foundation](BIOLOGICAL_CORTICAL_MICROCIRCUIT.md)
call for an evidence-traceable mouse visual-cortex circuit before functional
validation. This audit checks whether the previously documented six-ROI
MICrONS cohort can support that next structure-to-activity step. It does not
read any original data, infer synapses, run a simulator, or establish a
biological identity.

The [receipt](../data/empirical/microns/six_roi_admissibility_receipt.json)
binds the 13 existing public repository documents to exact byte sizes,
SHA-256 and Git blob hashes at commit
`1c67e182d15a371e0573d0d7ec51956d20c50f7a`. It records document-level
reconciliation only. The original provider sources, source artifacts,
private manifests, timestamps and provider terms were not accessed or
reverified in this audit.

The existing [MICrONS notes](../data/empirical/microns/) cite the official
functional-structural coregistration and ScanUnit method. They describe
one mouse subject/session cohort, not six independent animals. The exact
cortical area, layer and age are not qualified in those reviewed notes.
The public registry snapshot at the audited commit marks both the
MICrONS cortical-mm3 and DANDI:000402 entries as `metadata_registered`,
with `verify_per_release` license status. That registry status is not
provider authorization and does not erase the documented partial
acquisitions.

## What the public records actually support

The documented manual coregistration is materialization v1926, with an
explicit four-key ScanUnit join (session, scan, unit, field). The candidate
note reports 8,395 ScanUnit rows, 19,175 manual source rows, 1,322 matched
rows with 1,322 unique root IDs, and 566 matched rows in the selected
imaging field. These are historical reported denominators, not a newly
replayed join, a census, or a statistical validation of the mapping.
The six listed candidates have six distinct exact root strings in the
note. This does not independently establish the correctness of any
individual cell identity. Registration score and physical-distance
selection do not establish biological independence.

The existing six-ROI QC note records six distinct artifact SHA-256 values
and six validated 40,000-sample fluorescence traces. Five explicit acquisition-note
artifact digest entries agree with their respective QC
entries (the remaining initial pilot note does not explicitly give its
artifact digest). The following are coverage counts of explicit fields
in the reviewed acquisition notes, not claims that the missing fields
are absent from original manifests.

| Explicit documentary evidence | Documented | Missing from reviewed acquisition notes |
| --- | ---: | ---: |
| Artifact digest repeated in acquisition and QC notes | 5/6 | 1/6 |
| Exact DANDI release `0.230307.2132` | 4/6 | 2/6 |
| PlaneSegmentation row and RoiResponseSeries column positions | 5/6 | 1/6 |
| Exact selected sample interval | 5/6 | 1/6 |

All five explicitly recorded row/column positions agree within their
respective acquisition notes, and the five row positions are distinct.
No mapping is inferred from coincident numeric indices or from mask
number minus one. The complete common immutable-asset identity chain is
not qualified by these notes. The documents report finite,
strictly increasing individual trace axes and the sample-count/interval
summaries. The 240,000 documented fluorescence sample positions are not
a synchronized ensemble: **0/15 unordered ROI pairs** have an exact
shared-timestamp alignment witness in the reviewed documents. The
documentary audit does not classify artifacts, infer spikes or distinguish
motion/neuropil effects. Fluorescence amplitudes or excursion counts are
not firing rates.

## Structural admission is blocked

Six cohort vertices would require an observability audit of 6 × 5 = 30
ordered nonself directions. The reviewed public documents do not contain
a qualified, same-materialization selected-cohort synapse observation
receipt: **0/30 directions have qualified observation evidence in this
audit**. The other 30 directions are unqualified, not observed anatomical
absences. Neither an observed positive-edge count nor an observed
absent-edge count is available; both remain null. No graph or model is
constructed from the documented cell correspondences.

The immediate prerequisite is a separately authorized, exact-release
endpoint-specific observation receipt for the same six candidate roots,
retaining query completeness, missing rows, exact directed support and
provenance. In addition, an exact common NWB asset/version, row-to-column
crosswalk and timestamp-alignment/QC receipt are needed for those
recordings. These are future evidence requirements, not permission to
retry a provider, substitute a different cohort, infer absent edges,
or access original data. Use an already-authorized original only after
independent scope and provenance review.

A directionally observed synapse and a contemporaneous imaging signal
would still not establish measured synaptic efficacy, physiological sign,
causal influence or matched live dynamics. The source-circuit,
physiological-parameterization, functional-coupling and model-promotion
gates remain false. Mouse evidence is not H01 human cortical anatomy,
human cognition, or a whole-brain connectome.

## Regression scope

A small standard-library test pins and checks the sanitized receipt,
source-document hash roles, complete denominators, explicitly missing
fields and negative admission flags. It does not open source documents,
archives, source artifact identities, or timestamps in CI; the historical
source-document hashes were separately verified at the audited commit.
One local documentation review is not a new empirical experiment.
No provider query, acquisition, raw identifier export, model run,
or runtime-default change occurred.

```sh
python -m unittest discover -s tests -p test_microns_six_roi_admissibility_receipt.py
```
