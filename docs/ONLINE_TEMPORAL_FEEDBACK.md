# Online temporal prediction feedback

`OnlineTemporalPredictionFeedback` connects already-encoded sensory signals
to a separately trained `TemporalEmbeddingPredictor`. It maintains a bounded
context window per modality and computes one-step-ahead embedding MSE when the
window is full.

The raw MSE is mapped to a bounded urgency score:

`score = 1 - exp(-MSE / error_scale)`

The scale must be calibrated on held-out recordings for the exact encoder and
predictor versions. The score is not a probability or a semantic novelty label.

## Scheduling direction

Prediction error is computed after the current observation has been encoded.
It can therefore influence subsequent capture cadence and processing budgets,
but cannot decide whether the same raw observation should have been encoded.
A future controller can consume the last available score for each modality.

## State and scientific boundaries

- Context is bounded to `context_length` embeddings per modality.
- Encoder ID/version changes reset that modality's context.
- Timestamps must increase within each modality stream.
- Predictors are inference-only here; this component does not train them.
- A predictor that has not been trained and calibrated provides no meaningful
  biological or predictive-processing claim.
- Separate modality predictors are expected unless representations are known
  to share a compatible feature space.
