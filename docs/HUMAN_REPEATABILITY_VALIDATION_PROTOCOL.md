# Prospective protocol: repeatability-aware human neuron validation

Status: design proposal only; no new training, holdout access, or biological pass.
Date: 2026-12-29. Reference baseline: be1a62c3fc76284b36f5cfeaffb6736bb52a5a44.

## Motivation and evidence boundaries

The legacy human deterministic gates (first event within 10 ms, event matching
within 5 ms, count and subthreshold-voltage criteria) remain in place and must
continue to be reported without alteration. Their scope is not a universal
definition of biological fidelity. Simulation numerical convergence and
data-source integrity remain independent mandatory checks.

Mainen and Sejnowski (1995), [Reliability of spike timing in neocortical
neurons](https://redwood.berkeley.edu/wp-content/uploads/2018/08/mainen-sejnowski.pdf),
demonstrated stimulus-dependent repeatability: fluctuating inputs could evoke
millisecond-precise events, while constant-current responses were less
reproducible. This is not a measured human near-threshold error bound.
Jolivet et al. (2008), [A benchmark test for a quantitative assessment of
simple neuron models](https://lcnwww.epfl.ch/gerstner/PUBLICATIONS/Jolivet08.pdf),
compared predictions to repeated experimental responses and quantified intrinsic
reliability. Rossant et al. (2010), [Automatic fitting of spiking neuron
models](https://pmc.ncbi.nlm.nih.gov/articles/PMC2835507/), used a
chance-corrected event coincidence measure.

Project evidence: [repeat variability](HUMAN_L1_REPEAT_VARIABILITY.md)
reported approximately 22.15 ms mean absolute latency difference over
nominal-current pairs where both trials fired. This conditional statistic
does not establish an irreducible noise floor or exact stimulus identity.
For two observed first events separated by d, a single time point cannot
be within epsilon of both if d > 2 epsilon. Thus a 54.66 ms observed
spread is incompatible with a fixed common first-event prediction within
10 ms of every trial, conditional on the common-input and common-state
assumptions. It does not imply that a state-conditioned or probabilistic
model could not predict them better. These observations motivate a separate
prospective claim, not retroactive relabeling of failed results.

## Distinct claims, no cross-protocol substitution

| Stratum | Scientific endpoint | Not established by success |
| --- | --- | --- |
| Identical fluctuating input, repeated | Repeatable spike timing and event reliability | Near-threshold square-pulse accuracy |
| Near-threshold 1 s square | First-event probability and latency distribution, including silence | Precise individual stochastic spike times |
| Clearly suprathreshold 1 s square | Firing rate, count distribution, ISI and adaptation | Near-threshold onset |
| Separate 2 s suprathreshold square | Sustained firing and adaptation over declared windows; separate from 1 s | Rest/recovery fidelity when absent; any 1 s gate |
| Passive recorded epochs | Voltage, membrane response and time constants | Active spike dynamics |

Do not select a stratum by the candidate model's scores. Near-threshold
membership must use training-only current brackets. For the existing L1
first-event protocol, reuse the frozen definition and its evaluator:
adjacent training levels at most 10 pA apart, at least two accepted
repeats at each, all lower training repeats silent and all upper repeats
spiking. No replacement or reinterpretation of the existing cohort.

The Allen 2017 electrophysiology whitepaper describes 2 s suprathreshold
square currents at rheobase +40 and +80 pA repeated 3–4 times, at an
18 s onset-to-onset interval ([protocol, p.15](https://s3.amazonaws.com/webflow-prod-assets/689cfbd308fa7373b604d290/68ee796e6df1cc984c3ab432_Documentation_Cell_Types_Database-Electrophysiology_Overview.pdf#page=15)).
Inter-trial spacing is not proof of recorded quiet baseline or recovery.
The previously acquired five 2 s originals passed metadata checks (44/44)
but all five failed the existing stimulus-edge QC on their first trace.
They remain failed under that protocol and are excluded from this fresh
prospective evaluation; no rerun, reinterpretation or retrospective QC
adjustment is proposed.

## Prospective source and split contract

1. Before any new waveform access, freeze source version, license, asset
   identifiers, byte/digest pins, source-group exclusion list, protocol,
   selection rule, endpoint definitions and train/holdout assignment rule.
   Use only independently authorized data access. Do not substitute files
   after seeing waveforms or model performance; retain all exclusions.
2. Require finite aligned native stimulus/voltage axes, attested units,
   trustworthy current-clamp/Electrode identity, valid observed window,
   recording QC, and complete stimulus identity, including holding current,
   duration, waveform, time origin and the observable initial-state/history
   covariates. Group repeats only by verified exact command equivalence.
   Nominal metadata matches alone are insufficient. For the legacy
   full-window test, preserve the existing baseline/recovery conditions.
   For any new sustained-response endpoint, the required recorded windows
   and estimable endpoints must be specified *before* access, and missing
   context must be explicitly marked unassessable, not imputed.
3. Hold out complete current levels, waveforms/session groups or cells
   according to the frozen question; repeats of a heldout command may
   not cross into fitting. Distinguish within-cell command generalization
   from between-cell/donor generalization. File-level uniqueness is not
   evidence of donor independence.
4. Freeze candidate/controls, forecasts, seeds and preprocessing from
   training only. Record silence by a complete observed horizon
   (not by dropout). No fitting to heldout events, post-lock selection,
   threshold tuning or choosing the best of multiple heldout outcomes.
5. For a repeatability estimate, require at least four accepted identical
   trials per heldout group (exploratory project minimum, not an academic
   standard). Report group/cell counts and sample limitations. For an
   exploratory multi-cell claim require at least three scorable cells;
   report donor/session independence explicitly; for an independent
   population claim predeclare a separate power/sample-size calculation,
   independent donor-level design and new replication. Report all silent
   and spiking coverage; do not infer timing from all-silent groups.

## Metrics and pre-specified interpretation

A. **Repeatability reference** (heldout descriptive only). For each exact
repeat group, calculate all unordered pairwise event matching measures
with the legacy ±5 ms window, and the event-presence agreement and
latency-difference distribution conditional on both firing. Count all
pairs, separately report silent/event pairs, and never treat overlapping
pairs as independent. Also report repeat-to-repeat count error. For timing
comparisons report the median and distribution across eligible groups,
with cells weighted equally. Do not call the mean pairwise absolute
difference a lower bound on candidate error. A reference estimated from
heldout responses is a descriptive assessment only, not a training input,
tuning target or threshold chosen after seeing model scores.

B. **Timing-reliable fluctuating inputs**. Continue absolute 5 ms and
10 ms metrics; report chance-corrected coincidence and the biological
repeatability reference with its denominator. Apply any categorization of
high-repeatability conditions solely from independent training or
calibration controls before predictions are scored; absent that control,
report results without classification. Keep spike presence, count and
timing separately visible. A candidate's near-human repeatability on one
recording does not imply independent population fidelity.

C. **Near-threshold uncertainty**. Reuse
[HUMAN_L1_FIRST_EVENT_PROTOCOL.md](HUMAN_L1_FIRST_EVENT_PROTOCOL.md)
and [HUMAN_L1_FIRST_EVENT_EXECUTION.md](HUMAN_L1_FIRST_EVENT_EXECUTION.md),
not a duplicate fitting/evaluation implementation.
For a complete horizon T, score the normalized integral of squared
first-event CDF error over [0,T], and separately endpoint any-event Brier
loss. Include silence as probability mass beyond the horizon. The
existing forecast's deterministic AdEx and nearest-training empirical
CDF controls, its 10% relative timing improvement versus both nonzero
controls, strict majority of per-file wins versus both, and non-inferior
endpoint loss remain unchanged for that protocol. Require its existing
firing/silent and file-level coverage gates. Forecast success is not
neuron model promotion. Compare reliability and calibration of forecast
probabilities using fixed predeclared bins and retain bin counts. Do not
treat conditional latency precision alone as evidence when missed-event
rates are high.

D. **Sustained firing/adaptation**. On separate independently qualified
square-pulse cohorts, describe count/rate distribution, first event
(including censored observations), and declared early/late count or ISI
adaptation windows, with insufficient-event ISI flagged not zero.
Score count distributions using a proper discrete score such as CRPS
and use train-only empirical reference controls; never combine 1 s
and 2 s absolute spike counts or conflate adaptive F-I response with
anatomical fidelity. Do not assign a numerical pass margin until the
endpoint, baseline and data coverage are prospectively specified and
reviewed.

E. **Aggregation and uncertainty**. Score every eligible repeat.
Report within-group means, then equally weighted groups per cell and
cells equally. Show absolute losses, paired differences, missingness
and denominators. Repeat-pair or sweep-level resampling is not valid
for inference about independent humans; use group/cell/donor clustered
uncertainty only as supported by the sampling design. With insufficient
independent units, report descriptive results and abstain. Report all
predeclared strata separately; no pooling to rescue a failed result.

## Implementation and promotion boundary

The currently merged #523/#524 first-event protocol and synthetic-only
execution adapter already provide the near-threshold forecast and
controls. Reuse them where eligible, rather than duplicate the evaluator.
This design extends the scientific reporting framework; implementation,
review and later independent-source qualification are separate steps.
Archive legacy gates and historical outcomes verbatim alongside new
reports. No claim of biological equivalence, parameter promotion or
new model default follows from this proposal or from a forecast score.
Technical integrity, numerical parity, source QC and mandatory
platform/provider permissions are unchanged. All data-specific
identifiers and raw recordings remain private; publish only appropriately
sanitized aggregate results with source attribution.

A future training-objective study may use these same scientific endpoint
families for optimization on training data only, with a separate frozen
objective specification, candidate controls and synthetic metric tests
before accessing a new validation cohort. Any weights, normalizers,
model parameter bounds and selection rules must be predeclared rather
than inferred from holdout performance. Keep the historical voltage-aware
AdEx fit and evaluation as the untouched comparator. An improved
statistical forecast is not evidence that a change to the underlying
neuron dynamics improved; these claims must remain distinct.

