# Human AAL normalized-only regional rank-affinity holdout diagnostic

## Source and question

The independently acquired human AAL macro-scale tractography cohort
(official OSF data DOI 10.17605/OSF.IO/YW5VF, paper DOI
10.1038/s41597-022-01596-9, CC BY 4.0) has five original normalized
90×90 matrices and its ordered 90-region atlas labels verified by the
source pins. These are seed-region to visited-region probabilistic
tractography proportions, not axonal direction, individual synapses,
physiological weights, pathways, a human microconnectome or a whole-brain
model. See the existing `docs/OSF_HUMAN_AAL_ACQUISITION.md`.

The prior raw Count matrices failed the exact-integer semantic gate;
no source-supported rounding or count/probability equivalence is
established. That failure remains. This new **normalized-only rank
diagnostic** asks whether row-specific high-affinity membership in
the first three source matrices transfers descriptively to the two
previously reserved source positions, beyond a training-only global
popular-target reference and uniform nonself chance. No raw Count
file is opened, transformed or repaired. No MRI, demographic, clinical,
masks or other files are opened. No raw values, regional target lists,
per-subject rows, or individual records are published.

## Frozen split and computation

- Bind the original exact manifest, corrected atlas/normalized matrix
  parser, and prior acquisition/descriptive QC report with Git blob
  and SHA-256. The manifest's other entries are metadata only, never
  opened by this tool. Require the prior normalized-only integrity/atlas
  and raw-count failure flags unchanged.
- The allowlist contains exactly the ordered atlas label file and five
  normalized matrix files. Check each selected path and size/SHA256/MD5
  before parsing, reject symlinks or out-of-root paths, and reuse the
  existing strict Decimal matrix and label parser. Recompute all
  normalized-only aggregate descriptive QC (shape, nonzero counts,
  diagonal, finite range, row-sum and asymmetry diagnostics).
  No matrix is renormalized, symmetrized, rounded, clipped or changed.
- Freeze training slots 1–3 (first three lexicographic manifest positions);
  held-out slots 4 and 5 are accessed **only after** training has produced
  an immutable target-membership template and SHA-256 digest. No held-out
  data are allowed in the template or baseline. These are two reserved
  positions from an existing cohort, not a representative sample or
  an independent external replication.
- For each source row, use the exact odd-sample median of each stored
  Decimal proportion across the three training matrices. Choose a
  fixed **five** positive nonself target membership. A row with fewer
  than five positive values or an exact tie crossing the fifth/sixth
  boundary is ineligible, never padded or arbitrarily tie-broken.
  Ties within selected membership do not make the membership ambiguous.
  Keep seed-to-visited orientation; do not infer physical directional
  anatomy. This is an unweighted rank-affinity diagnostic, not a
  model weight or synapse constructor.
- Freeze a global-target popularity baseline from training only: count
  each eligible individual-training top-five row membership's target
  appearances, then for every source row choose the five most frequent
  positive-count nonself targets, with the **same exact cutoff-tie and
  insufficient-positive refusal**. This controls for generally popular
  targets, not every network confounder.
- For each held-out matrix separately, compute exact same top-five
  membership; report candidate, baseline, and held-out eligibility
  strata. Compare both predictors on **identical common eligible rows
  only**. Measure each shared-target count, hit fraction, mean Jaccard,
  aggregate overlap histogram and paired per-row comparison. No
  unscorable row is replaced or treated as a zero hit. No common rows
  means result undefined (not a negative).
- The analytic uniform nonself target-set chance reference has expected
  shared targets per row 25/89 and expected hit fraction 5/89. This is
  not a degree- or strength-matched biological null. Report separately
  whether the predeclared consensus overlap exceeds the training-only
  global popularity baseline and this chance reference on each
  held-out matrix. A both-held-outs directional descriptive indicator
  is true only if both are measurable and exceed both controls; it is
  undefined if either has no comparison. No significance, biological
  validation or model adoption follows from that indicator. The
  denominators and limitations must accompany any result.

No target membership or threshold is tuned after test access. There is
no model deployment/default change, raw-count repair, inferred sign or
physiological affinity, or external data/network access. Source AAL
order is retained verbatim; it does not independently validate anatomical
localization.

## Reproduction and validation status

Use the existing isolated acquisition directory that previously passed
source integrity checks; there is no downloader:

```sh
python -m scripts.osf_aal_rank_affinity_holdout --root /private/osf_acquisition
python -m pytest tests/test_osf_aal_rank_affinity_holdout.py -q
```

Optional `--manifest` and `--qc-report` must be the exact pinned
repository metadata and prior aggregate receipt. Source and report
pins and fixed protocol are in
`data/empirical/osf_human_aal/rank_affinity_holdout_protocol.json`.

Ten synthetic CPU tests passed with the exact corrected source parser:
higher-than-Decimal-context precision and cutoff-tie handling,
insufficient/zero rows, matrix bounds and preserved asymmetry, fixed
three-input median, training-only popularity, exact paired control
metrics, empty comparison refusal, held-out eligibility/common rows,
training-before-heldout and immutable template digest, path allowlist
and exactly six admitted read calls, metadata/normalized QC mismatch.
No genuine normalized or raw-count matrix was read by the diagnostic
author. The authorized private run of this exact protocol is a
separate stage; no actual overlap result is reported here.
