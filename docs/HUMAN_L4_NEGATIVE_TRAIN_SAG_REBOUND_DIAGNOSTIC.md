# L4 negative TRAIN-only sag/rebound mechanistic diagnostic

**Actual bounded same-cell diagnostic, negative result.** The persistent
balance-state hypothesis reduced raw PRE residuals but failed independent
negative calibration stability; the separate repeated-negative stimulus
screen found no qualifying existing repeated baseline data. Rather
than retuning PRE offsets or adding unvalidated parameters, this
prospectively fixed diagnostic asks whether sustained hyperpolarization
on four previously exposed negative TRAIN groups motivates an additional
slow restorative current. It does not fit active dynamics or change
any prior firing or prehistory threshold.

## Source and locked method

The exact previously authorized local L4 original and historical
stimulus-only role lock were verified before and after. The four
distinct negative TRAIN groups were the only response episodes
inspected; no positive, high holdout, old negative or old lower
holdout, or other layer response access. Exactly the previously
observed pre-100 ms/main-1000 ms/recovery-100 ms windows at 50 kHz
were extracted, with explicit aligned voltage/current SI units,
conversion/offset and finite native samples. No new response window
was used. Original passive QC was reproduced 4/4. Since the previous
numerical frozen passive triple was not retained in the aggregate
receipt, exact original code on these same previously exposed
negative TRAIN observations recovered it with prior identical
0.3427051365337847 mV level-balanced RMSE, optimizer success and no
bound touched. No new passive hypothesis or active parameter choice.

Fixed baseline is median [-100,0) ms, legacy initial V0 is last
5 ms median. Native baseline robust sigma is 1.4826 times median
absolute deviation; require sigma <=0.5 mV and original drift
<=2 mV. Require no adjacent native voltage jump >5 mV outside
+/-5 ms around step onset and release, original no suprathreshold
voltage, and all absolute injected current plateaus within 1 pA
of measured holding/step level before, during and after main
step. No smoothing, offset correction, artifact deletion or
future-response tuning.

Early trough is the minimum median across nine predetermined
20 ms bins [20,40), [40,60), ..., [180,200) ms. Late median is
[800,1000) ms; passive analytic prediction uses the exact original
frozen parameters and same selected early/late bins. Observed depth
is baseline minus trough. Valid depth requires at least
max(2 mV,5 sigma), with late voltage still below baseline.
Observed sag = late minus early, ratio = sag/depth if valid,
excess sag = observed minus passive same-bin sag. No clipping.
Predetermined same-cell cross-level motivation requires all four
extra QC checks pass, and at least 3/4 distinct command groups each
with valid depth, sag >=max(1 mV,5 sigma), ratio >=0.10 and excess
sag >=max(1 mV,5 sigma). This is engineering motivation only,
not a biological acceptance gate or statistical replication.

After release, rebound is maximum median of four predetermined
20 ms bins [10,30), [30,50), [50,70), [70,90) ms relative to
release, minus the observed pre baseline; compare frozen passive
prediction at the same selected bin. Corroboration requires both
raw and excess rebound >=max(1 mV,5 sigma); it is descriptive
only and cannot substitute for sag criteria. No recording tag
or per-sweep values are exported. Only aggregate metrics with
n>=3 and counts are reported.

## Actual result

All four original and additional QC checks passed. Median robust
baseline sigma 0.069497 mV, baseline drift 0.062495 mV, maximum
non-edge adjacent jump 0.218749 mV; median pre/main/recovery current
maximum deviations each 0 pA. Valid depth 3/4. Median observed
depth 4.062504 mV (all four measured), observed sag 0.312496 mV
(all four positive), passive same-bin sag -0.000356 mV, and excess
sag 0.312911 mV. Median valid sag ratio 0.063025 (n=3).
**0/4** groups met the predeclared sag criteria. Fixed threshold
median 1 mV. The small positive descriptive sag is not a stable
cross-level mechanistic signal under the frozen requirements.

Median observed rebound above baseline 0.296872 mV, passive
same-bin rebound 0.151478 mV, excess rebound -0.057731 mV.
**0/4** met the corroboration criterion. Signed observed minus
passive early/late/rebound-bin medians respectively -0.178536,
-0.053400 and -0.057731 mV; median passive full-window RMSE
0.355871 mV. Aggregate medians need not be additive across groups;
per-group residual identity was checked internally.

No predeclared cross-level motivation to add an h-current or
additional slow conductance was found on these four disclosed
negative commands. This does not prove absence of HCN or other
physiological conductance, nor exclude other dynamic mechanisms:
unknown current bias, passive-model/holding or electrode
measurement effects and limited same-cell single-sweep sampling
remain confounded. No new alternative parameter is adopted or
retuned on this result, and no response from the five predeclared
high-range holdouts or original holdouts was opened.

Measured execution 0.956800 s under 120 s, peak RSS 105,123,840 B
under 128 MiB. Source and role lock verified. No raw, identifying
source/sweep/current labels, private code or waveform exported.
