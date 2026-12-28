# L4 signed pre-onset residual decomposition

**Actual TRAIN-only algebraic diagnostic, not causal inference or
fitting.** One separately approved bounded pass on the previously
authorized L4 original, 25,610,671 bytes, exact prior private
source/receipt verified before/after. Exact previous stimulus-only
lock reverified:
081ad60c22fda3d2a6d0a118d6e991f0a72a3e44d1634da8c65936e14186c64f.
No positive post-onset response read, no high or old holdout, L3/noise
read, optimizer, threshold change or promotion. Provider manual QC
unconfirmed; same-cell exploratory. No source/sweep/current-level
identifiers or waveform values reported.

## Predeclared decomposition

Same frozen same-cell negative TRAIN passive (four accepted,
training RMSE .3427051365mV exact prior match) and original fixed
default active parameters. Same hardened causal prehistory estimator,
exact 4996 pre-onset samples and five 999-interval windows, no model
state correction or new loss. All 23 positive TRAIN windows rechecked:
15 lower, 8 high. Reproduce earlier 20/23 eligibility and exact role
residual medians before reporting group diagnostics. All reproduced;
three high TRAIN refused, only held-last consistency criterion.
No subsequent response read.

For each window, signed pA mean terms derived from unchanged
integrated membrane balance, with fixed fitted prehistory start-state
estimate from first four windows, not post-onset response:
(1) absolute delivered current integral;
(2) leak integral -gL(V-EL);
(3) legacy exponential integral;
(4) negative capacitive charge -C delta V;
(5) negative driven adaptation -integral h;
(6) negative inferred initial-state exponential contribution -A_j w_start.
Divide by window duration 19.98ms. First-four average signed
components, final-window components and their differences.
Maximum absolute reconstruction identity error
3.9968028886505635e-15 pA; predeclared tolerance 1e-8 pA.
Reproduced actual earlier residual RMS/absolute/spread and eligibility.
Aggregate groups lower15, high8, high eligible5, high refused3;
do not emit subgroup n<3. Additive means sum to mean signed
residual, medians of absolute components do not sum.

## Actual algebraic findings

Mean signed last-window minus first-four residual change:
lower +1.193800pA, high +3.521972pA, high eligible +1.372986pA,
high refused +7.103614pA. In the three high refused training
histories the mean additive components of that +7.103614pA change:
- current 0pA;
- leak +0.388152pA;
- exponential -0.000001435pA;
- negative capacitive charge +0.142225pA;
- negative driven adaptation +0.577188pA;
- negative inferred initial-state exponential +5.996051pA.

The inferred initial-state term is the largest algebraic contribution
(about 84.4% of net mean change). In that same descriptive subgroup
first-four mean leak +14.845427pA was nearly canceled by the
inferred-state term -14.694887pA; final window leak +15.233579pA,
inferred-state term -8.698837pA. That term becomes less negative
under the fixed estimator's assumed decay, leaving positive
balance residual. In the five eligible high histories the corresponding
mean initial-state change is only +0.052387pA; total mean change
+1.372986pA. These are computed contributions under fixed model
and fitted prehistory state, **not measurement of actual cellular
adaptation or proof decay is the biological cause**. Other
unmodeled current, membrane/passive mismatch, measurement/initial
state errors or model assumptions may have the same algebraic role.

Absolute delivered-current holding-deviation max, RMS and final
minus first-four current change were constant across high8, median
zero; undefined rank associations, not evidence of a current-change
correlation. Native median absolute delta V also constant across
high8 (0.0312477mV); this is a sample-change diagnostic, not
instrument noise estimate. Median final-window signed endpoint
delta V refused3 -0.0312477mV vs eligible5 -0.1249984mV.
No evidence that larger endpoint change alone explains refusals.
Across high8 descriptive Spearman correlation with absolute
last residual: abs endpoint voltage delta -0.646718,
abs last-minus-first-window mean voltage -0.595238,
abs median-half voltage drift +0.345916. No p-values,
no causal association claim; n=8, potentially mathematically related
to residual, small groups and no donor independence. Full
aggregate-only component table and stability medians supplied in
receipt; no individual data.

## Scientific conclusion and limits

The balance mismatch is localized algebraically to the assumed
initial-state decay term more than the measured current change or
capacitive endpoint contribution in this fixed diagnostic. This does
not identify a biological mechanism, justify changing adaptation
parameters or relaxing 5pA, or validate a noiseless measurement.
The previous diagnostic still abstains 3/23, so no full-cohort causal
state comparison or new candidate. No further read or fit after this
one bounded diagnostic. The L4 high holdout remains untouched;
old source/holdout outcomes not reused.

Original hardened estimator public SHA256
6f7017e83742a5da1ba2738a9b2057701ef3ee7d08b07ec2d01d77017f4d8f54
(blob ee4baa729ad605634289698b4b0fb8914ca0432a), original helpers
additional_active.py bb6b15afc97e8516ae1d06f8b1acd501cce7a962 and
calibrate_passive.py 92c35afd6c0e1615ff292fc6d16420a5cdc79872.
Exact private executed diagnostic script59920 bytes SHA256
07ccd2accaa3b56c4b1fd3787ad4d9a12ce62afb0f557c731b92deea5f8ec91c,
not published (contains private source/role pins).
