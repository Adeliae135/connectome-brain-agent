# Human cortical receptor summary: descriptive S2 intake

This opt-in, standard-library-only module checks the shape and identity of a
locally supplied derived table. It neither downloads the article nor opens or
parses a PDF, and no original PDF, derived density table, participant record or
raw data are included in this change. No registry status, live runtime, model
parameters or training path is modified.

## Exact source and attribution

Karl Zilles and Nicola Palomero-Gallagher (2017), *Multiple Transmitter Receptors
in Regions and Layers of the Human Cerebral Cortex*, Frontiers in Neuroanatomy
11:78, [DOI 10.3389/fnana.2017.00078](https://doi.org/10.3389/fnana.2017.00078).
Copyright 2017 Zilles and Palomero-Gallagher. The [publisher's article and
license](https://www.frontiersin.org/journals/neuroanatomy/articles/10.3389/fnana.2017.00078/full)
identify the CC BY license and the original observations as Supplementary Table
S2. Retain the authors' attribution and publication citation. The
[publisher's S2 PDF](https://public-pages-files-2025.frontiersin.org/articles/293524/file/table_2.pdf/293524_supplementary-materials_tables_2_pdf/1)
is a 24-page document. Its 911,466 bytes and SHA-256
`cdf360d4ad4a8d5ffc3b085cff16c8fd9f0b7bad103456aac0990c9ad3592863`
were independently checked against the reviewed intake; the publisher's
Content-MD5 was independently confirmed as well.

The privately reviewed 197,507-byte UTF-8 project extraction has SHA-256
`41a028256ac2ebd73f6a00ca3ca744dfb23618a0ec5eae4e59e19a38bb64b3d9`.
It is a *derived* extraction, not a publisher-provided CSV. The pin is this exact
extraction and not an identity guarantee for future re-exports, new article
versions, or reconstructed tables. A legitimate alternative extraction needs
separate review and its own provenance.

The assays describe regional/stratum receptor binding densities from three
postmortem human brains, not individual observations. Mean and SD use fmol/mg
protein. Three cortical strata and their whole-depth mean are four views, not
four independent samples. Assays with overlapping receptor components are not
disjoint synaptic populations.

## Contract and boundary

- Preserve the exact native printed assay/area labels and stratum keys. There
  are 15 assays by 44 areas by four views (2,640 unique keys). The only missing
  triples are the granular stratum of area 24, for all 15 assays. That is 2,625
  reported triples and 15 missing triples, not 2,640 independent observations.
- A row carries its source page (1 through 24), unscaled printed nonnegative
  integer density mean and SD, the decimal CV text with three fractional
  digits, and the report-only arithmetic flag. All three numeric fields are
  absent together or present together. Blank CSV fields become Python `None`
  and serialize back to blank, never zero. A printed zero is not missing.
  Whole-depth summaries remain explicitly separate.
- The initial intake flagged 1,406 of 2,625 printed CVs as incompatible with
  a simple SD/mean ratio under the stated rounding assumption. The module
  preserves that flag and the CV text; it does **not** recompute, fix or
  interpret the CV. Schema validation alone does not independently establish
  the flag arithmetic or the table's source identity. Do not infer authors'
  calculations, uncertainty weights, sample sizes or model parameters from it.
- Source-page bounds and consistency within each four-view area/assay group
  are structural checks, not independent verification of page contents. Only
  the exact reviewed CSV size and SHA-256 pin establish byte identity to that
  extraction. Neither source pin nor the structural schema establish biological
  replication or scientific suitability.

For shape/null testing use `parse_s2_schema(text)` and
`serialize_s2_schema(rows)`. A structurally valid fabricated table is not
an admitted source. Use `load_pinned_s2_csv(raw_bytes)` to verify the exact
reviewed extraction before parsing. It accepts exactly the built-in bytes
type, preventing a bytes subclass from overriding decoding after the hash check.
Serialization creates a CSV, not a fresh
provenance receipt. These functions have no filesystem, network or runtime
side effects. The tests use fabricated values only; no biological data is
required for CI.

Receptor density supplies descriptive tissue context only. This dataset
establishes no neuronal or inter-area edge, direction, sign, neuronal count,
synaptic efficacy, kinetic rate, delay, fitted parameter, learning rule, or
sensory computation. No atlas crosswalk or physiological inference is implied.
