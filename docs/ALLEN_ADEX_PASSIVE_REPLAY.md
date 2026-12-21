# Held-out AdEx Replay for Allen Passive Calibration

This evaluator runs the existing `AdExNeuron` implementation on held-out
hyperpolarizing Long Square sweeps. It compares the repository's generic
default passive parameters with the per-specimen passive RC candidates
estimated by `evaluation.allen_passive_calibration`.

## Run

```bash
python -m evaluation.allen_adex_passive_replay \
  --input-dir ./allen-mouse-pilot-output \
  --output ./allen-adex-passive-replay.json
```

## Experimental control

Both replay conditions use the same AdEx equations and numerical settings.
Only the passive parameters differ:

- Default condition: the repository's current generic AdEx defaults.
- Candidate condition: specimen-specific resting potential, leak conductance,
  and capacitance from the passive calibration stage.

Adaptation coupling and spike-triggered adaptation are set to zero in both
conditions. This deliberately isolates the passive parameter contribution
before fitting adaptation. The exponential threshold and reset parameters
remain unchanged. No gradients/autograd are used and no live model is changed.

The measured current step is represented by its median injected current.
Measured voltage is sampled at approximately 0.1 ms intervals, with the
actual effective interval recorded per sweep. Initial voltage is the median
from the 200 ms immediately preceding stimulus onset.

## Metrics

For each held-out current level, the report records voltage RMSE, mean bias,
and maximum absolute error for both conditions. Validation and test results
are summarized separately. The candidate-minus-default RMSE is negative when
the candidate has lower error.

## Interpretation

A reduction in RMSE on hyperpolarizing sweeps supports the passive
parameterization for those held-out current levels only. It does not establish
better spike timing, firing-rate adaptation, active dendritic behavior, or
generalization to another cell. The next calibration stage must evaluate
depolarizing sweeps and fit the AdEx exponential threshold and adaptation
parameters separately.

The task-specific current-level split holds out current levels within the
same cell. It is not an independent-cell holdout. The current pilot is a
selected mouse VISp subset and cannot support population-level cell-class
claims.

The output never writes candidate values back into `AdExParameters` or a
running neural model.
