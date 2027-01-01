# Native human sensory receptor context (prospective metadata-only adapter)

This candidate is intentionally separate from the live ANN/SNN paths and the
prior independently reviewed S2 extraction loader. It classifies a native
source key, not a model area, neuron, synapse, anatomical edge or fitted value.
The adapter never reads a data file or returns a density. It is not a registry
promotion, a new atlas or a cross-atlas mapping. No empirical payload is in the
candidate or required in its tests.

## Source identity and terms

Zilles K and Palomero-Gallagher N (2017), *Multiple Transmitter Receptors in
Regions and Layers of the Human Cerebral Cortex*, Frontiers in Neuroanatomy
11:78, [DOI 10.3389/fnana.2017.00078](https://doi.org/10.3389/fnana.2017.00078).
Copyright 2017 by the authors. The [publisher article and CC BY license](https://www.frontiersin.org/journals/neuroanatomy/articles/10.3389/fnana.2017.00078/full)
identify Supplementary Table S2 as the primary data. Retain attribution. Native
areas are from the paper's region-specific cytoarchitectonic or combined cyto-
and receptorarchitectonic definitions and its cited Brodmann/JuBrain studies.
The article's illustrative brain is not a registered numerical crosswalk.

The previously acquired [publisher S2 PDF](https://public-pages-files-2025.frontiersin.org/articles/293524/file/table_2.pdf/293524_supplementary-materials_tables_2_pdf/1)
is 911,466 bytes, SHA-256 `cdf360d4ad4a8d5ffc3b085cff16c8fd9f0b7bad103456aac0990c9ad3592863`.
The two-parser verified *project extraction* (not a publisher CSV) is 197,507
bytes, SHA-256 `41a028256ac2ebd73f6a00ca3ca744dfb23618a0ec5eae4e59e19a38bb64b3d9`.
No new download. Both were rehashed in the existing private source directory.
The independently accepted V2 `data/human_receptor_summary.py` candidate
(Git blob `85093cbdd3c4c76b25c668a1ab770fc77cef4867`) provides the separate
exact-built-in-bytes size/SHA gate followed by schema validation. Merge or
activate no density lookup on the basis of this proposal alone. The caller's
source namespace string is not evidence of byte identity.

## Native sensory label eligibility

The mapping is a deliberately conservative modality tag from the source Methods
and Results (section *Normalized Fingerprints of Cortical Areas*). The category
and tier are source-oriented descriptive labels, not a physiological hierarchy
or connection direction. No regional mean, normalized z-score or count is
recomputed. All labels are exact, case sensitive, UTF-8 strings.

| Modality | Primary core anchor | Additional early regions | Higher areas |
|---|---|---|---|
| Visual | `V1` | `V2d`, `V2v`, `V3A`, `V3d`, `V3v`, `V4v` | `FG1`, `FG2` |
| Auditory | `41` | `42` | none admitted |
| Somatosensory | `3b` | `3a`, `1`, `2` (also primary S1 areas in the paper) | `5L`, `5M` |

The source describes the V3A/V3d and V3v/V4v groups in dorsal and ventral visual
streams, respectively. Preserve distinct source labels for V2d/V2v and FG1/FG2.
The author cites histoarchitectonic area 17 for V1; dorsal/ventral portions of
area 18 for V2d/V2v; hOc3d, hOc4d, hOc3v and hOc4v for V3d, V3A, V3v and V4v.
These are provenance anchors, not aliases accepted by this adapter. Do not map
the source to a different atlas by spelling similarity: `V2`, `A1`, `S1`,
`BA17`, `BA41`, hemisphere-suffixed labels, HCP-MMP, DK, AAL, H01 and MICrONS
names do not establish the same area or sampling volume. Require a versioned
independent spatial/anatomical crosswalk with registered coordinate space,
parcel boundaries, hemispheric coverage, provenance and explicit uncertainty
before mapping native tags to another atlas. Abstain on ambiguity.

The 27 other native areas remain in the original S2 context but ineligible in
this limited lookup. Areas `20`, `21`, `22`, `36` are temporal association rather
than unambiguously unimodal auditory territory; `38` is temporopolar and
`37B`, `37L`, `37M` are temporo-occipital transition. The remaining parietal,
cingulate, motor and frontal records likewise receive no invented sensory
assignment. `24` is outside the proposed scope and its fifteen absent granular
triples remain absent, not zero. Never use one neighboring region to fill a
missing label, stratum, receptor or modality.

## Assay and stratum policy

All fifteen native assays are discrete source keys. The transmitter family is
descriptive metadata only: glutamate (`AMPA`, `NMDA`, `kainate`), GABA
(`GABAᴀ`, `GABAᴀ/BZ`, `GABAᴃ`), acetylcholine (`M₁`, `M₂`, `M₃`, `α₄β₂`),
noradrenaline (`α₁`, `α₂`), serotonin (`5-HT₁ᴀ`, `5-HT₂`), dopamine (`D₁`).
`GABAᴀ/BZ` is a benzodiazepine binding-site assay and is not an independent
synapse population to sum with `GABAᴀ`. Additional subunit, isoform, ligand,
cell-type or polarity assignments are not inferred. Do not collapse Unicode
printed keys into ASCII guesses or merge receptor families as if their binding
densities represented disjoint individual receptors.

Supra-/granular/infragranular refer to grouped layers I–III, IV, and V–VI,
respectively. `all_layers` is a separate whole-depth summary, not an independent
fourth observation or a computed mean of the three cortical strata. Preserve
the printed stratum name and view without distributing a grouped density among
individual layers. No layer presence can be inferred from absence of an assay.

## Private source QC and proposal gate

The three donors' regional tissue binding-density summaries (ages 72–77)
are not subject-level or neuron-level observations. Mean/SD are fmol/mg
protein; printed CV and the descriptive arithmetic flags must be retained
without correction, imputation or weighting. The prior independent extraction
review checked 2,640 keys, of which 2,625 are present and 15 are missing, with
660 PDF parsing row agreements. For this proposal, existing exact CSV label,
presence and QC-flag counts were inspected without exporting actual values:

| Native label subset | Areas | Keys (each assay × each view) | Present | CV ratio warning |
|---|---:|---:|---:|---:|
| Visual | 9 | 540 | 540 | 182 |
| Auditory | 2 | 120 | 120 | 40 |
| Somatosensory | 6 | 360 | 360 | 132 |
| Selected total | 17 | 1,020 | 1,020 | 354 |
| Held | 27 | 1,620 | 1,605 | 1,052 |

Each selected stratum independently has 255 keys; the three primary-core
areas have 45 per stratum. This is key/presence accounting, not donor samples,
biological replication, neuronal counting or quality-weighted statistics.
CV flags are the source extraction's report-only values; a warning does not
prove an error or establish the original calculation, and a non-warning does
not establish precision. The validator does not silently correct the flag.

### Prospective integration limits

1. Require independent review and CI of the prior exact S2 schema/loader and
   this metadata-only candidate on an exact main SHA. No public raw CSV/PDF.
2. Only in a later separately reviewed source adapter, load the private
   built-in bytes through the independently pinned V2 loader, match the exact
   approved native label key, keep the original typed summary unchanged, and
   label it `regional_stratum_receptor_binding_density`, with source page,
   DOI, extraction hash and unit. Do not admit a schema-valid fabricated table.
3. Unknown source, species, area, assay, stratum, mixed atlas, ambiguous region
   or absent summary must refuse; do not return zero, interpolate or infer a
   counterpart. Require an explicit source-area selection and independently
   justified crosswalk for model atlas use.
4. The binding density is a regional, postmortem, tissue/protein-normalized
   measure. It lacks cell localization, receptor count per synapse, synapse
   density, conductance, unitary response, kinetic constants, reversal
   potential, direction and plasticity measurements. Do not convert it to
   numerical ANN or SNN parameters, weight priors, E/I ratio, learning rate,
   receptor-specific conductance or sensory computation. No live path, default
   behavior, training, claim of sensory-cortex reproduction or roadmap gate
   changes as part of this proposal.

`describe_native_sensory_key(...)` is strictly opt-in metadata classification.
Its output has no empirical value field (only the unit label), and possession
of a metadata tag never authorizes source access or integration.
