# Predictive Sparse Runtime

## Purpose

PredictiveSparseRuntime routes features with sufficiently large prediction errors to an expensive downstream processor. It is a control layer between a cheap prediction/scoring path and a higher-cost neural or sensory-processing path.

For each feature:

\`\`\`
error = actual - predicted
score = abs(error) / max(uncertainty, uncertainty_floor) * salience
\`\`\`

An optional exponential moving average smooths the score. Previously active features use a lower threshold (hysteresis) to reduce rapid activation/deactivation oscillation. An optional per-batch hard budget keeps the highest-scoring eligible features, while mandatory features are always retained.

## API

- PredictiveSparseRuntime(config): create the controller.
- initial_state(batch_size, feature_count, device, dtype): create caller-owned state.
- step(actual, predicted, state, step_index, uncertainty, salience, mandatory_mask): return the next state and sparse routing result.
- PredictiveSparseState.to_sections/from_sections: checkpoint the score EMA and previous active mask.

Inputs and diagnostics use dense [batch, feature] tensors. The downstream payload is compact:
- active_indices: [event, 2] pairs of batch and feature indices.
- active_prediction_error: signed residual values for selected features.
- active_scores: normalized scores for selected features.

The result also exposes dense masks/scores for diagnostics and reference testing.

## Intended integration

1. A low-cost predictor estimates the next sensory/circuit representation.
2. The controller compares the actual representation with the prediction.
3. Only selected feature indices are dispatched to a high-cost Meso/Micro processor or sensory expert.
4. The processor returns updated features/state, which can inform the next prediction.

Mandatory features can carry safety-critical, task-critical, or externally requested information through the gate even when their prediction error is small.

## Important limitations

- This is a prediction-error routing controller, not a learned predictive model.
- The current reference implementation receives dense actual/predicted tensors and computes residual scores for every feature. It saves compute only when the predictor/scorer is cheaper than the expensive processing it skips.
- It does not infer biological precision weighting, cortical hierarchy, or a dopamine signal. Uncertainty and salience are explicit caller-supplied inputs.
- A hard active-feature budget can discard moderately surprising features; tune it against task quality and missed-event rate.
- The threshold is expressed in normalized residual-score units, not physical units.
- Variable-length event extraction and per-batch budget selection may synchronize accelerators. No CUDA/MPS speedup is claimed.
- This component is not yet wired into AdaptiveMultiScaleRuntime, EventDrivenConductanceLIF, or the cross-scale feedback loop.

## Validation targets

The tests cover normalized error routing, uncertainty and salience, EMA smoothing, hysteresis, per-batch budget enforcement, mandatory feature retention, checkpoint continuity, and input/state validation.

Future integration must additionally measure:
- fraction of high-cost feature/circuit computations avoided;
- false-negative rate for task-relevant prediction errors;
- downstream task quality at matched compute budgets;
- end-to-end latency, memory traffic, and energy on CPU, CUDA, and Apple Silicon;
- dense-versus-sparse output equivalence when every feature is selected.
