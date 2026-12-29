# Descriptive endpoint calibration of frozen first-event forecasts

This is a standalone prospective reporting utility for the probability
calibration requirement in the [repeatability-aware protocol](HUMAN_REPEATABILITY_VALIDATION_PROTOCOL.md).
It uses the already merged [first-event evaluator](HUMAN_L1_FIRST_EVENT_PROTOCOL.md)
and the original scoring and cohort aggregation functions. There is no new
optimization, simulator, model, data download, gate, or retrospective pass.
No actual human data or locked human forecast has been scored by this addition.

## Input contract and usage

Only after the existing [execution adapter](HUMAN_L1_FIRST_EVENT_EXECUTION.md)
independently verifies the recorded source, QC/split and immutable forecast
archive, the caller may supply the matching restored forecasts and complete
first-event observations for each pinned cell. Files that fail upstream QC or
identity remain explicit `None` entries. Out-of-bracket queries remain
abstentions rather than silent observations. The reporting function performs
the original sweep/level pairing, complete-horizon checks and proper scoring
via `score_batch`; it does not authenticate raw recordings or a forecast archive
itself and is not a substitute for those upstream checks.

```python
from data.empirical.human_patchseq.first_event_reliability import endpoint_reliability

# Each value is (restored_predictions, complete_observations) or None.
report = endpoint_reliability(pinned_file_ids, verified_file_records)
```

The existing forecast and cohort gates remain unchanged. This separate
report has not been wired to a live raw-data executor; it is available for a
future independently approved prospective locked cohort report.

## Definition

For each original method and scope (all bracketed and dense near onset),
compute probability of at least one event in the complete 1,000 ms window
as `p = 1 - silent_mass`, and observed event indicator `y` (an observed event
at 1,000 ms counts; a complete silent sweep is not a boundary event).

Fixed bins: [0, .25), [.25, .50), [.50, .75), [.75, 1]. No adaptive bins
or rounding. Weight repeats equally within a command level, levels equally
within each scorable cell and scorable cells equally across the scope:
`w = 1 / (number_of_cells * levels_in_cell * repeats_at_level)`.
Each bin reports raw sweep count, distinct cell-level count, contributing
file count, summed weight, weighted mean prediction, weighted event fraction,
and weighted Brier contribution. Empty bins have count and weight zero and
null means. No individual IDs or observations are emitted.

Sum the bin Brier contributions and verify arithmetic agreement with the
original equal-level/equal-cell endpoint Brier score, with an arithmetic-only
absolute tolerance of 1e-12. Never replace the proper score or its historical
10%/coverage/paired-win criteria with a bin difference. Limited coverage
is descriptive (fewer than three scorable cells or fewer than two contributing
files with events or silence), not a new pass. Donor independence is not
asserted. The output is an endpoint reliability table, not individual spike
timing calibration or a neuron fidelity result.

## Validation

Synthetic-only tests cover exact bin boundaries, the 1,000 ms endpoint,
unequal repeats and equal cell/level weights, separate methods and scopes,
explicit exclusions, abstentions, all-silent/all-firing coverage, missing
or malformed records, and order/input immutability. No engine or fitting
action, raw data or external service is needed.
