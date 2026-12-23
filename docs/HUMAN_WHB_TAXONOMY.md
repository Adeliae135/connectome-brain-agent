# Human whole-brain transcriptomic taxonomy integrity

## Source and scope

Siletti et al., *Transcriptomic diversity of cell types across the adult
human brain*, Science 382 (2023), [DOI](https://doi.org/10.1126/science.add7046).
The [Allen Brain Cell Atlas WHB taxonomy](https://alleninstitute.github.io/abc_atlas_access/descriptions/WHB-taxonomy.html)
provides the derived cluster labels and counts under
[CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/).
This verification is strictly noncommercial research. It does not grant
permission to use the source in a commercial or general-purpose model.
No raw CSVs or derived cell-level label tables are redistributed. The
code and aggregate integrity report do not train or modify the simulator.

The current published atlas manifest dated 20261201 lists four taxonomy
metadata CSVs at exact version 20240330. The same CSV entries were also
verified in the 20250531 manifest used in the official tutorial. Only
these four CSVs were obtained, not the added MapMyCells objects, 70 GB
expression matrices, individual gene expression or donor records.
`whb_pins.json` records the manifest SHA-256, file sizes, provider MD5
and independently computed SHA-256 for each file. Explicit HTTPS path
allowlist, no redirects, and 2 MB aggregate scientific-data budget.

## Actual validation (2026-12-23)

| Evidence | Count |
|---|---:|
| Verified CSV files | 4 |
| Verified taxonomy bytes | 1,651,191 |
| Superclusters | 31 |
| Intermediate clusters | 461 |
| Terminal subclusters | 3,313 |
| Additional neurotransmitter annotation terms | 20 |
| All annotation terms | 3,825 |
| Explicit annotation membership rows | 13,252 |
| Validated hierarchy edges | 3,774 |
| Validated aggregate term population roll-ups | 3,825 |
| Sampled nuclei assigned to terminal clusters | 3,369,219 |

Every leaf has exactly one membership for each of the four annotation
sets. Every subcluster points to one intermediate cluster and every
intermediate cluster to one supercluster; memberships agree with those
parent links. The separate neurotransmitter annotations are not tree
parents. All term population totals equal the sum of the associated
terminal cluster counts; all four sets account for the same 3,369,219
sampled nuclei, not four distinct sets of nuclei.

**Critical counting detail:** the membership CSV repeats each target
term's aggregate count for every leaf member. Summing that column
directly overcounts. Use leaf-level counts from `cluster.csv`, joining
by cluster alias. The integrity checks enforce this distinction. The
sampled counts are not unbiased anatomic cell-type proportions (source
study sampled about 100 locations in three donors and enriched neurons).
Transmitter annotations reflect molecular evidence, not measured release
or synaptic sign. There is no verified mapping to the previously
collected Patch-seq files or to H01 connectivity, and no morphology or
direct physiological measurements are supplied by these four tables.

## Reproduction

```sh
python -m data.empirical.human_taxonomy.verify_whb \
  --noncommercial-research --output artifacts/human-whb-taxonomy.json
```

Standard-library validation; no credentials, paid services, or new
packages required for acquisition. A targeted public-repository CI
workflow reacquires the exact four sources and compares the aggregate
integrity results against the registry. Only aggregate counts and
provenance are uploaded. Other components and any future model-use
rights require separate review.
