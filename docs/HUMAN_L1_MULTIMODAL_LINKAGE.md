# Exact human L1 Patch-seq multimodal linkage

## Source and permitted scope

Chartrand et al., *Morpho-electric and transcriptomic divergence of the
layer 1 interneuron repertoire in human versus mouse neocortex*,
[Science DOI](https://doi.org/10.1126/science.adf0805).
The [published data availability statement](https://pmc.ncbi.nlm.nih.gov/articles/PMC11864503/)
explicitly lists public processed expression and extracted feature data:
[author repository](https://github.com/AllenInstitute/patchseq_human_L1)
and [Zenodo archive](https://doi.org/10.5281/zenodo.8310226), as distinct
from controlled-access human sequence-level data. We use only the freely
provided processed analysis files at Git commit
`7777857c1b89b19735e45fd9c9bd7493cc1d805c`. See the
[Allen terms](https://alleninstitute.org/legal/terms-of-use).
This is noncommercial research; the repository software license is not
treated as an unconditional license for the data. No commercial model
training, controlled sequences, or raw cell records are redistributed.

Three exact bounded publicly released files, 13,713,231 bytes total:
`human_l1_dataset_strict.csv`, `RawFeatureWide_human+derivatives.csv`,
`ps_human.RData`. Provider Git blob SHA-1 and independent SHA-256 and
size are pinned before verification. No R scripts are executed.
[Author preparation script](https://github.com/AllenInstitute/patchseq_human_L1/blob/7777857c1b89b19735e45fd9c9bd7493cc1d805c/transcriptomics_r_scripts/prepare_data.r)
identifies the processed expression values as FPKM and explicitly assigns
the expression column names from the sample IDs. Only sample/specimen
identities and selected scientific features are used; unrelated donor
and clinical columns are neither analyzed nor emitted. The source
RData is parsed as data with rdata, and the temporary file is removed.

## Actual verification (2026-12-23)

| Verified evidence | Count |
|---|---:|
| Strict author cohort rows (human, source Tx QC pass) | 272 |
| Expression export samples | 404 |
| Gene features | 50,281 |
| Finite, nonnegative FPKM values in export | 20,313,524 |
| Exact matches by BOTH sample ID and specimen ID | 250 |
| Matched FPKM values | 12,570,250 |
| Strict records missing from expression export | 22 |
| Expression export records outside strict cohort | 154 |
| Source t-types represented in matched subset | 10 |
| Source human morphology feature rows | 86 |
| Strict rows with morphology features confirmed against separate table | 78 |
| Expression-matched rows with confirmed morphology features | 71 |
| Expression-matched rows with available ephys, passing source general QC and long-square feature QC | 194 |
| Three-way expression + QC-qualified ephys + matching morphology | 46 |

The expression axis equals annotation sample order and both identifiers
are unique. Mismatched or ambiguous identifiers fail; missing cells are
not reassigned. The separate morphology table independently agrees on
axon and basal dendrite total-length measurements for all 78 flagged
strict records by explicit specimen ID. The 250 expression-matched
records are all author-flagged L1 types. Missing/failed electrophysiology
QC is excluded; feature values are source-derived, not an independent
analysis of the raw voltage trace.

Selected expression markers, detection defined as FPKM > 0 in the 250
exact matches (not a biological expression threshold):

| Gene | Detected cells | Median FPKM |
|---|---:|---:|
| GAD1 | 249 | 491.347122457 |
| GAD2 | 240 | 241.584816688 |
| SLC32A1 | 183 | 13.271173756 |
| SLC17A7 | 51 | 0 |
| LAMP5 | 143 | 19.577115763 |
| VIP | 33 | 0 |
| PAX6 | 73 | 0 |
| MC4R | 43 | 0 |
| SST | 167 | 45.397884108 |

Do not classify physiological transmitter sign solely from these
expression values. Source-derived ephys feature medians in the 194
QC-qualified matches: input_resistance 296.815365553 (193 present,
1 missing), tau 0.017156058 (194 present), rheobase_i 29.999998093
(194 present), retained in source units. Three-way morphology features:
axon_total_length median 12004.71936, basal_dendrite_total_length
1537.0426975, each 46 present. No imputation, no transfer to other
datasets or population abundance assumptions. These are same-study
explicit IDs, **not** a claim of disjoint donors, and have not been
matched to the earlier separately acquired DANDI or NeuroMorpho cohorts.
No neuronal model is calibrated, trained, or promoted in this step.

## Reproduce

```sh
python -m pip install -r requirements-human-l1-linkage.txt
python -m data.empirical.human_l1_multimodal.verify_linkage \
  --noncommercial-research --output artifacts/human-l1-linkage.json
```

The targeted free public-repository CI job downloads only the three
pinned files, independently verifies aggregate counts and selected
feature/marker results, and uploads only an aggregate report. Do not
publish raw or row-level clinical data. Stronger model calibration
requires grouped held-out physiology and independently sourced
validation, with no donor leakage or parameter promotion on failures.
