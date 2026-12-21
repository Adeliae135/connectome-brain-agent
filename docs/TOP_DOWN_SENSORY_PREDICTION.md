# Top-down sensory prediction contract

This module defines the bidirectional interface between higher cortical areas
and the sensory cortex.

A higher area publishes `TopDownSensoryPrediction` with:
- target modality and exact observation timestamp,
- source region and encoder ID/version,
- expected sensory embedding,
- confidence (used as a precision-like weight).

After the sensory encoder processes the observation,
`TopDownSensoryPredictionComparator` compares the expected and observed
representations using cosine distance normalized to [0, 1]. It returns a
`SensoryPredictionError` whose `precision_weighted_error` is the raw error
multiplied by prediction confidence.

## Important boundaries

- Prediction and actual signal must refer to the same modality, exact timestamp,
  and encoder version. Mismatched representations are rejected rather than
  compared.
- Confidence is an externally supplied precision proxy, not a learned
  biological precision estimate.
- The comparator does not itself create predictions, train encoders, or update
  synapses. Higher-area prediction generation and downstream plasticity/
  scheduling integration are separate components.
- Cosine error measures representation mismatch, not semantic surprise or
  causal novelty.
