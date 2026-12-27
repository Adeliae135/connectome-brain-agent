# Human L1 source-derived passive / rheobase feature distributions

**Actual processed-source acquisition and descriptive CSV analysis, not a fresh waveform experiment.** This noncommercial research extends [the prior linkage report](HUMAN_L1_MULTIMODAL_LINKAGE.md), but does not reproduce its expression-matched population. No prediction, biophysical fit, model selection, model promotion or human raw waveform access occurred.

## Source and receipt

Author [public processed analysis repository](https://github.com/AllenInstitute/patchseq_human_L1/tree/7777857c1b89b19735e45fd9c9bd7493cc1d805c) for Chartrand et al., [Science DOI 10.1126/science.adf0805](https://doi.org/10.1126/science.adf0805), pinned commit `7777857c1b89b19735e45fd9c9bd7493cc1d805c`. Follow the [Allen Institute research/noncommercial terms](https://alleninstitute.org/legal/terms-of-use) and source attribution. The software license does not guarantee unrestricted data reuse. The project's committed [source pins](../data/empirical/human_l1_multimodal/source_pins.json), blob `e2aa28d40f72de74ed260f249b7f90cbe917b727`, and [original adapter](../data/empirical/human_l1_multimodal/verify_linkage.py), blob `7e756b05bade8095aef368358b5f52b4c56f3015`, freeze the exact files and acquisition path, including no redirects.

The three files were fetched once using the original direct, immutable public GitHub raw URLs in the Dot's CPU process. Every expected byte count, Git blob SHA-1 and independent SHA-256 matched; no alternate route or additional data. All raw bytes existed only in volatile memory (read-only workspace). Nothing was redistributed, and no current locally persisted copy is asserted.

| Public author file | Exact verified bytes | SHA-256 |
|---|---:|---|
| human_l1_dataset_strict.csv | 1,142,487 | `506e860b2301081edc2276c3c709f7b4566008225004babca92da99e11083cca` |
| RawFeatureWide_human+derivatives.csv | 50,249 | `f2a9db64c19de7fbd26ccfe28a2ffa003f2581650ea0ca5f155f7306cb0139d7` |
| ps_human.RData | 12,520,495 | `e1da2c32e40665f046c93753c9453e780a043ae740720f4127dfadf3339fa28d` |
| Total | **13,713,231** | separate exact file pins |

The RData payload was verified as bytes **only**, not decoded: neither rdata, R nor pyreadr was available. The original independently verified same-study expression link produced 250 exact dual-ID matches, 194 source-QC long-square ephys and 46 triple-linked records. The new CSV-only cohort must not be conflated with those counts or used as independent donor/cell evidence.

## Descriptive cohort and calculation

Use only selected scientific columns, validate unique source specimen/sample keys internally, require human and source transcriptomic QC flags. Independently check the separate morphology table's author-flagged same-specimen axon and basal-dendrite length values at original tolerance. From 272 strict CSV rows and 86 morphology-table rows, retain ephys available, source general QC not failed, and source long-square feature QC not failed. No cell-level identifiers or demographic/clinical data are emitted, and no missing values are imputed. Result: **208** QC-qualified strict CSV records, 48 with matched morphological features; **207** have all three intrinsic features. This is a convenience/author-selected cohort, not a human-cell census.

Report available-case quartiles with the linear quantile convention; Spearman rank correlation on the same 207 complete case rows, tied values handled by average ranks. No significance tests: donor groups are unresolved. The source data may overlap earlier Patch-seq experiments and cannot establish independent fitting or a prospective holdout.

| Author feature | Present | Missing | Q25 | Median | Q75 |
|---|---:|---:|---:|---:|---:|
| input_resistance | 207 | 1 | 238.939688 | 296.406269 | 369.718790 |
| tau | 208 | 0 | .014606761 | .017431384 | .021424396 |
| rheobase_i | 208 | 0 | 20 | 29.999998 | 40 |

The official [IPFX subthreshold documentation](https://ipfx.readthedocs.io/en/latest/ipfx/ipfx.subthresh_features.html) identifies its input resistance and membrane time constant conventions; the [IPFX feature-collection source](https://github.com/AllenInstitute/ipfx/blob/master/ipfx/bin/run_feature_collection.py) exposes the extractors' feature keys. These are not an exact documented transformation chain for this author CSV at the pinned commit. Keep the values in **source units**, do not assign units or compute capacitance from mixed medians, and do not infer a conductance distribution or calibrate model parameters. A primary article page returned a challenge during unit-definition lookup; no retry or alternate route to that page.

Complete-case Spearman: input_resistance vs tau **+.308219**; input_resistance vs rheobase_i **−.648085**; tau vs rheobase_i **−.405537**. This observed joint dependence cautions against sampling the intrinsic features independently; it does not establish causation or a distribution of population-wide physiology. Retain three-feature joint measurements internally for future approved research; do not release individual values.

### Author t-type summaries

Publish named strata only when >=10 complete-case and >=10 total records. Keep blank labels as unknown, not a biological type; four smaller named strata (25 records) remain suppressed. The report preserves their aggregate denominator. No cells are relabeled or moved to a different type.

| Author t-type | Records / complete | Median input_resistance | Median tau | Median rheobase_i |
|---|---:|---:|---:|---:|
| ADARB2 MC4R | 25 / 25 | 360.539824 | .018141383 | 20 |
| LAMP5 DBP | 12 / 12 | 238.640592 | .017090697 | 45 |
| LAMP5 LCP2 | 13 / 13 | 277.968794 | .015510150 | 29.999998 |
| LAMP5 NMBR | 71 / 71 | 252.937615 | .016107141 | 40 |
| PAX6 CDH12 | 31 / 30 | 336.546972 | .023930876 | 20 |
| VIP TSPAN12 | 17 / 17 | 374.625057 | .017124633 | 20 |

Accounting: 169 named displayed rows + 14 unknown + 25 suppressed = 208. Author t-type labels are not firing or synaptic-sign validation. Lower median source rheobase_i for some types suggests a reason to preserve stratified prospective comparisons, not a reason to fit those already-derived labels as heldout outcomes.

## Reproduction and next independent gate

[Exact aggregate receipt](../evaluation/results/human_l1_processed_prior.json) contains only source pins, aggregate descriptive quantities, counts, and explicit limitations. The actual receipt derives from a single in-memory run of the prior pinned adapter's CSV selection and feature rules. A local-only reproduction utility implements the same algorithm, including all three file hash checks. It does not download, execute R, decode expression data, or publish raw/individual records. Six deterministic synthetic tests pass (Python 3.12.16, NumPy 2.3.5, SciPy 1.17.0); one test exposed floating-point constant-input correlation handling, corrected to report null for exact constant arrays. The final packaged utility was not replayed on the raw inputs because the prior process ended and retained no on-disk bytes. The actual values were produced by the precursor computation described above; no claim of a second actual-source replay.

```sh
PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 python -B scripts/human_l1_processed_prior.py --self-test
# After providing the authorized exact three originals under SOURCE_ROOT/data:
PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 python -B scripts/human_l1_processed_prior.py --source-root SOURCE_ROOT
```

Before a *distinct* future biophysical experiment, establish exact units from the authoritative source and verify fresh, independent dense repeated current-step records, frozen passive gates, pre-first and count guards, and strict time/voltage/event holdouts. These source-derived statistics can guide the study design (including stratification), but cannot be fresh holdout labels, a proxy for true rheobase, a substitute for native firing data or grounds for promotion.
