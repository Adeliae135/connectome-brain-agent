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


## Bounded prediction mailbox

`TopDownPredictionBuffer` accepts predictions before the corresponding
sensory observation arrives. Predictions are queued independently per modality,
must be published in nondecreasing target-timestamp order, and are consumed at
most once when the exact target timestamp is observed. Late predictions are
discarded; future predictions remain pending. The queue has a configurable
per-modality capacity and drops the oldest prediction on overflow, with an
observable counter. Encoder ID/version mismatches are discarded rather than
compared in an incompatible representation space.

The buffer is a transport/matching primitive. A higher cortical module must
still generate and publish the expected representation. The online sensory
stream runtime must explicitly call the buffer after encoding to close the loop.
