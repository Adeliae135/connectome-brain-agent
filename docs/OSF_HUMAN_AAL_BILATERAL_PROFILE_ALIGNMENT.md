# Human AAL normalized bilateral profile alignment

## Scope

The Phase 1 roadmap requires explicit source-specific anatomical mappings and
provenance before attempting real circuit construction. This diagnostic tests
whether exact **named bilateral AAL label correspondence and mirrored target
coordinates** preserve the stored seed-to-visited profiles across the five
existing source matrices. It differs from the #546 top-five rank-affinity
holdout: all 90 source rows enter a fixed continuous profile comparison,
without ranking or an estimated template. It is not an independent new
cohort.

Source: [OSF dataset DOI 10.17605/OSF.IO/YW5VF](https://doi.org/10.17605/OSF.IO/YW5VF),
[publication DOI 10.1038/s41597-022-01596-9](https://doi.org/10.1038/s41597-022-01596-9),
CC BY 4.0, AAL 90 non-cerebellar regions in provider source order.
The exact acquisition manifest, QC helper, prior report and normalized-only
allowlist helper are pinned in the protocol and receipt. The six source files
are verified again by byte size, SHA256 and MD5, and the previously verified
normalized-only descriptive QC is reproduced. No raw Count file is opened;
the raw-count exact-integer semantic gate remains failed. Row sums are not
generally one, so no probability-distribution or stochastic-transition
interpretation is made. No row normalization, clipping, symmetrization,
rounding, threshold, template fitting, MRI, clinical or demographic data.

## Prospective schema correction before matrix access

The initially frozen experiment required exact `<name>_L` and `<name>_R`
suffixes. The initial implementation passed ten synthetic tests, but the
actual **label admission** failed with "missing exact bilateral label suffix".
The verified 2,047-byte provider atlas label file has 90 exact leading
`L <name>` / `R <name>` labels and zero matching suffix labels. No normalized
matrix files had been opened and no profile outcome existed. This original
refusal and the initial implementation/test hashes are retained in the
protocol.

The coordinating agent authorized one prospective source-schema correction:
switch the exact grammar to leading L/R, allow the exact publisher
name punctuation and single spaces, and require the paired base names to
match without trimming, case-folding, index adjacency, fuzzy matching or
other normalization. Only the parser docstring, regular expression,
refusal message and capture-group order changed in the implementation.
Eleven revised synthetic tests passed, including the publisher-style
punctuation and rejection of suffix, case or spacing coercion.
The new hashes were recorded before opening any normalized matrix.
The comparison design, sample, masks and controls were unchanged.
The protocol is a preserved retrospective serialization of the previously
communicated decision sequence, not a claim of a pre-outcome Git commit.

## Fixed comparison design

For each of the ten unordered source-slot pairs (earlier slot source, later
slot comparison), use all 90 source rows, including both named hemispheres.
Require exactly 45 bilateral base names and a bijective, self-inverse mirror
map. A fixed wrong-base decoy is the next name in lexicographically sorted
base-name order, cyclically wrapped, in the opposite hemisphere. It must not
have a fixed point or equal the true counterpart.

For each row, mask both bilateral labels of the true seed base and both
bilateral labels of the wrong-base seed, identically across all comparisons.
This removes any advantage from diagonal zeros or seed/decoy columns:
86 of the 90 target columns remain. Compare the source profile to:

1. Correct opposite-hemisphere named seed and target columns mirrored by
   the exact label counterpart map.
2. Wrong-base opposite-hemisphere seed and mirrored target columns, the
   fixed label-identity decoy.
3. Correct counterpart seed and unmirrored target columns, the fixed
   target-axis decoy.

Use squared cosine, `(x·y)^2 / ((x·x)(y·y))`, for the stored nonnegative
profiles. Decimal values convert losslessly to Fraction. Comparisons and
paired medians use exact rational arithmetic; binary64 only displays final
aggregate scalars. Squared cosine compares profile shape irrespective of a
common positive scale; it does **not** make the source rows probability
distributions or create a transformed matrix. Zero norm in any profile
refuses that entire comparison. Report planned, eligible and ineligible
counts, zero-norm reasons, exact wins/ties/losses and medians across the
pooled eligible set and each of the ten source-pair groups. If a source pin or
matrix gate fails, refuse the run rather than substitute sources.

The controls are deliberate alignment perturbations, not formal statistical
nulls or known anatomical negatives. The source pairs share the same
convenience-cohort matrices and rows: 900 comparisons are not 900
independent subjects.

## Actual CPU result

The authorized local cache supplied the six pinned files (378,773 bytes).
All 90 labels form the required 45 named bilateral pairs, exactly bijective
and self-inverse. All 900/900 fixed comparisons completed, all ten groups
had 90/90 eligible comparisons, and no zero-norm or missing comparison.
No raw Count file was opened. Revised CPU synthetic tests: 11/11.

| Pooled profile score | Median squared cosine | Correct mirrored wins / ties / losses |
|---|---:|---:|
| Correct named seed, mirrored targets | 0.763197 | reference |
| Fixed wrong-base seed, mirrored targets | 0.002774 | 899 / 0 / 1 |
| Correct named seed, unmirrored targets | 0.000070631 | 900 / 0 / 0 |

The median **paired** difference is +0.715573 versus wrong-base and
+0.746632 versus unmirrored. All ten source-pair groups have strict-majority
wins against both controls; group six includes the one wrong-base loss.
The exact aggregate JSON retains all group denominators, scores and losses;
it does not include source subject identifiers, individual region rows,
coordinates, raw matrix entries, fitted weights or reconstructed pathways.

This supports preserving the named bilateral atlas mapping and target-axis
correspondence when aligning these five specific normalized tractography
exports. It does not establish biological homology, independent replication,
population cross-subject reliability, axonal direction, anatomical absence,
individual synapses, conductivity, physiological efficacy, circuit
simulation or human whole-brain reconstruction. Neither the failed raw
Count gate nor the prior #546 holdout limitations change. No functional
promotion, admitted model or runtime/default change is justified.

## Reproduction

From a repository checkout at the pinned source/helper bytes, with the
existing authorized original files (not committed):

```sh
python -m unittest discover -s tests -p test_osf_aal_bilateral_profile_alignment.py
python -m scripts.osf_aal_bilateral_profile_alignment \
  --root /private/source/root \
  --manifest /private/frozen_manifest.json \
  --acquisition-report /private/actual_acquisition_qc_report.json
```

The command prints aggregate JSON and has no network or raw-count reads.
The separate exact-receipt regression checks the committed aggregate and
frozen source/test pins, not a new empirical-data validation.
