# Prospective repeat-calibrated passive evaluation

**Evaluation-only, fabricated tests.** This protocol records two independent
judgments rather than adding every biological condition to a single conjunction.
It does not change previous thresholds, previously reported outcomes, active
spike evaluation, runtime admission, or model selection.

## Track F — scoped functional prediction

Use full native passive waveform RMSE, with the pre-stimulus convention,
window, command and sample alignment declared before evaluation. The caller
must use verified identities, units, QC, and source/role receipts. An exact
current command group cannot be divided across TRAIN and HOLDOUT in one cell.
Source/sweep and group identities, calibration and prediction bytes are pinned.
The pure helper returns a metadata-only held allowlist; a separate I/O
supervisor must enforce it before opening any held samples and preserve a
one-shot read marker. The helper itself neither opens data nor proves the
authenticity of externally supplied evidence.

For each TRAIN command group with at least three repetitions, predict each
repeat by the pointwise mean of the other repeats, with no outcome alignment.
Average RMSE within group, then equally across groups in each cell/stratum.
Use at least four distinct TRAIN commands and three repeats per held command
in this prospective protocol. A separately verified positive TRAIN-only
resolution floor is required. Reference scale is max(repeat RMSE, floor);
missing, unverified or mismatched evidence abstains rather than inventing a
threshold. Freeze predictions and threshold before any held response access.

Within the same declared protocol stratum, the descriptive functional
noninferiority criterion is held group-balanced RMSE / reference scale <= 1.10.
The repeat count, four-group minimum and 10% margin are prospective engineering
choices, not universal physiological norms. The same-cell reference stratifies
by protocol, not by arbitrary cross-cell pooling. Equal stratum then equal cell
aggregation is descriptive, not a population claim; future population admission
requires independent donors, donor-balanced sampling and a prespecified
uncertainty/power protocol. Any changed margin or model requires a new untouched
cohort. Default-model superiority should be reported separately rather than
forced when a default already predicts within repeat variability.

The present implementation is restricted to passive waveform prediction.
Active firing requires separately frozen near-threshold presence/count and
suprathreshold timing strata, repeat-calibrated proper scores (Brier, CRPS,
censor-aware first-event scores) and held data. Do not infer active competence.

## Track P — physical identification

The effective lumped RC parameters C, gL and EL are not direct measurements of
individual ion channels or membrane compartments. A distinct evidence path uses
a repeat-aware validated likelihood or other justified independent uncertainty
estimate, independently verified passive features (input resistance, onset and
recovery time constant, holding-corrected resting potential), and a frozen
precision policy. An objective profile from soft-L1 alone is not a likelihood
confidence interval. This module accepts only explicit policy inputs and
separate verified receipt references; it cannot establish their truth.

Each claimed parameter requires an interior nonzero interval, sufficient
predeclared precision and independent feature agreement. Missing, unverified,
or incomplete evidence is insufficient; boundary/width/agreement failures are
reported. Existing normalized Jacobian condition number <=100 remains an
unchanged **legacy numerical diagnostic**, not an additional functional cutoff.

## Claims and test boundary

- F-pass/P-fail or insufficient: functional surrogate only, in the tested
  scope; no validated physical parameters or prior for untested extrapolation.
- P-pass/F-fail: parameter evidence does not establish predictive admission.
- Both pass: scoped support only; no automatic model promotion.
- Otherwise exploratory. Historical results remain untouched.

Fifteen fabricated tests cover reference arithmetic, per-group and per-cell
weighting, explicit floor, insufficient repeats/strata, identity and split
failures, held poison access, tampered freezes, counterfactual held outcomes,
physical evidence and unchanged legacy labels. Counterfactual reruns occur
only on fabricated fixtures. No human recording was accessed.

Research rationale: experimental feature variability in
[Van Geit et al., BluePyOpt, 2016](https://doi.org/10.3389/fninf.2016.00017),
passive response feature extraction and model validation in
[Teeter et al., 2018](https://doi.org/10.1038/s41467-017-02717-4), and
practical parameter identifiability in
[Raue et al., 2009](https://pubmed.ncbi.nlm.nih.gov/19505944/).
The project-specific margins above are proposals, not thresholds endorsed
by those studies.
