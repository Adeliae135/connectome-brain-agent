# Allen Depolarizing AdEx Replay

This stage evaluates the existing AdEx neuron on depolarizing Long Square
sweeps after passive membrane parameters have been estimated from
hyperpolarizing sweeps.

## Run

```bash
python -m evaluation.allen_adex_depolarizing_replay \
  --input-dir ./allen-mouse-pilot-output \
  --output ./allen-adex-depolarizing-replay.json
```

## Comparison

For each specimen with a valid passive candidate, the evaluator compares:

- Generic AdEx passive defaults with the repository's default adaptation
  parameters.
- Specimen-specific passive candidates with the same default adaptation
  parameters.

Both conditions use the same AdEx implementation, the same current waveform
summary, the same initial measured baseline voltage, and the same numerical
integration interval. The spike cutoff is fixed at -20 mV to match the
threshold-crossing definition used for measured spikes.

The positive-current sweep levels receive a separate deterministic
current-level holdout split. Repeated sweeps at the same current level remain
in one partition. The original acquisition split is preserved in the report.

## Metrics

The report includes actual and predicted spike counts, firing rates, spike
times, ISI CV, spike-frequency adaptation index, spike-count error, firing
rate error, matched spike-time MAE, and subthreshold voltage RMSE.

Subthreshold RMSE masks a fixed window around both measured and predicted
spikes because this point-neuron implementation does not reproduce the full
action-potential waveform. The mask width and replay interval are recorded
explicitly.

## Interpretation

This is a baseline replay, not an optimizer. It tests whether passive
calibration also improves depolarizing responses when the existing adaptation
parameters are enabled. The output is intended to identify which remaining
AdEx parameters require fitting.

A lower subthreshold voltage error does not imply better spike timing or
adaptation. A model may match the f-I curve while missing spike onset, ISI
structure, or frequency adaptation. Inspect each metric independently.

Current-level holdouts are within-cell validation, not independent-cell
generalization. The pilot is a selected mouse VISp subset and cannot establish
cell-class population statistics. No parameters are automatically written
back into the model.

The Vip specimen is skipped if its passive calibration does not have enough
hyperpolarizing current levels. Additional recordings are required before
fitting or generalizing its cell-specific parameters.

## Licensing

The acquisition manifests record Allen Institute terms as noncommercial
research only unless written permission is obtained. Do not use these data or
derived parameters commercially without the required written permission.
