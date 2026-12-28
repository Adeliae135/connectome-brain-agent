# Exploratory adult-human L2 passive calibration (TRAIN only)

This is a deidentified, aggregate-only account of a two-cell
adult-human Allen L2 passive-calibration exploration. Its purpose is
to assess passive calibration before the separate active-response
follow-up. It is not a validated population model, a firing-fit
result, or approval to promote a candidate.

## Source contract and partition

The legacy source explicitly identifies AI Pipeline 1.0 and NWB 1.0.5,
and stored data already in SI units. The absent offset field is valid
for NWB 1.0.5. The source-specific normalization uses this explicit
legacy contract, without reapplying the embedded conversion or inventing
a numeric offset. This does not create a general unit or missing-offset
rule for NWB or another source, and this documentation does not change
the generic decoder. Metadata and
command quality control passed 89/89 recorded checks. This is
technical source/protocol QC, not biological validation or evidence
that independent-source exclusion is complete.

| Deidentified ordinal | Negative TRAIN sweeps passing recorded QC | Negative held-out sweeps locked and unread |
|---|---:|---:|
| 1 | 3 | 1 |
| 2 | 2 | 1 |
| Total | 5/5 | 2 |

The recorded TRAIN-only value count is 2,005,000. No Noise response
or held-out response values were read. The two negative held-out
sweeps remain locked; there is no held-out response QC, loss, latency, event
match, or biological acceptance result inferred from their presence.
The original strict repeat gate is **false**. The exercise is
exploratory, and independent-source exclusion remains incomplete.

## TRAIN-only passive outcomes

| Deidentified ordinal | Initial default passive level-balanced RMSE (mV) | Fitted passive level-balanced RMSE (mV) | Reported condition number | TRAIN-only leave-one-level-out (LOLO) |
|---|---:|---:|---:|---|
| 1 | 7.734945 | 1.154043 | 10.9981 | 3/3 pass |
| 2 | 9.072501 | 0.222461 | 38.96247 | Not evaluable: one TRAIN level remains after leave-out |

These fitted TRAIN errors describe improvement on the passive objective
in the available TRAIN records only. They are not prediction errors
on an independent holdout. The LOLO result for ordinal 1 remains an
internal TRAIN comparison, not independent validation. Ordinal 2's
LOLO was not evaluable and is neither a pass nor an observed failure.
The reported condition numbers do not establish parameter
identifiability or population-level generalization.

## Follow-up and constraints

A separate [calibrated Noise1 TRAIN follow-up](HUMAN_L2_CALIBRATED_NOISE1_TRAIN_FOLLOWUP.md)
is now reported, distinct from these passive results. It does not
qualify active firing or unlock the heldouts. Preserve the original repeat and acceptance
gates, locked heldouts and the separation between technical QC,
TRAIN calibration and independent biological validation. Do not select
or promote a model on these results. No firing-timing or count
qualification, full-population claim, default/runtime change or biological
superiority follows. Independent-source checks and prospectively controlled independent
active-response validation remain required.

The [sanitized aggregate](../data/empirical/human_patchseq/archive/human_l2_exploratory_passive_calibration/aggregate.json)
records only ordinal-level counts, metrics and limitations. No private
identifiers, source-file digests, raw values or private artifacts are
included. Archive guard tests verify the summary and its negative
qualification status without reading or running the source.
