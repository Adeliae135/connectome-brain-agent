# Exploratory adult-human L2 calibrated Noise1 TRAIN follow-up

The separate [passive calibration](HUMAN_L2_EXPLORATORY_PASSIVE_CALIBRATION.md)
reported technical metadata/command QC (89/89) and five of five
negative TRAIN sweeps passing recorded QC. Those are passive-stage
quantities, not active-response QC denominators or firing-model
validation. This follow-up is an exploratory active-response
diagnostic on the previously exposed Noise1 TRAIN data from the two
deidentified adult-human Allen L2 cells, not an independent test.

## Recorded protocol scope and negative eligibility

Each cell had 37 candidate evaluations once, with four exact TRAIN
repeats per cell (74 candidate evaluations across both cells, eight
distinct TRAIN repeats and 16 repeat visits; visits are not independent
replicates). The recorded sample count is 21,816,000 previously
exposed TRAIN samples. No Noise2 or negative held-out response values,
or other negative response values, were read in the active stage.
The prior negative heldouts remain locked and unread.

All 8/8 TRAIN repeat transfer checks passed. **Zero of 74 candidates
were hard-event eligible under the nonbound requirement.** Transfer
passing does not substitute for event eligibility. There is no primary
or native qualification, biological validation, model promotion or
holdout result. Independent-source exclusion remains incomplete.

## Ordinal 1: fixed default vs diagnostic selected

The previous fixed-trained winner touched a bound and is not used as a
comparison for this ordinal. The reported diagnostic comparison is:

| TRAIN metric | Fixed default | Diagnostic selected |
|---|---:|---:|
| Count MAE | 15 | 1.5 |
| Missed firing (8 observed firing epochs) | 8/8 | 0/8 |
| Firing-only F1 | 0 | 0.219557 |
| Censored first-event error (ms, cap 100) | 100 | 55.1875 |
| Conditional first-event error (ms) | Undefined (no observed firing epoch predicted) | 93.8575, 8/8 event-containing epochs |
| Voltage RMSE (mV) | 8.541582 | 13.202292 |
| Strict passing epochs | 1/12 | 0/12 |

The reported selected joint gate is false. The count and firing
coverage improved on the exposed TRAIN data, but voltage RMSE and the
strict epoch count worsened. The conditional first-event error is not
defined for the default and must not be imputed or compared as a
numerical baseline.

## Ordinal 2: previous fixed-trained winner vs calibrated selected

| TRAIN metric | Previous fixed-trained winner | Calibrated selected |
|---|---:|---:|
| Count MAE | 7.166667 | 4.166667 |
| Firing-only F1 | 0.218379 | 0.356299 |
| Censored first-event error (ms, cap 100) | 22.8725 | 31.2225 |
| Conditional first-event error (ms, 8/8 firing epochs) | 22.8725 | 31.2225 |
| Voltage RMSE (mV) | 8.069999 | 11.209861 |
| Strict passing epochs | 0/12 | 4/12 |

Both comparisons predicted all eight observed firing epochs with no
missed or false firing. The censored and conditional first-event
metrics are identical as reported. Although count, firing-only F1 and
the strict epoch count improved on TRAIN, first-event error and
voltage RMSE worsened. The selected joint gate is false.

## Interpretation and abstention

The separate count-gain-vs-calibrated-baseline indicator is true for
both ordinals. This is a distinct comparison from the two numeric
baseline columns above; no unspecified numeric calibrated-baseline
metrics are inferred. Neither TRAIN diagnostic selection is an
eligible production candidate. The 0/74 hard-event eligibility finding
and both negative joint gates remain unchanged. Retain the existing
strict criteria and passive-stage/active-stage/independent-validation
separation. No full-population, physiological superiority, native or
primary qualification, or live/default-runtime improvement is claimed.

The [sanitized aggregate](../data/empirical/human_patchseq/archive/human_l2_calibrated_noise1_train_followup/aggregate.json)
contains these reported ordinal counts/metrics and scope flags only;
it contains no raw response data, private identifiers, original-file
digests, private artifact references or fitted parameter values.
Archive checks verify the summary, comparison denominators and
negative qualification status without executing a candidate.
