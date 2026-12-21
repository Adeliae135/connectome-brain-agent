# Trainable top-down sensory prediction head

TopDownSensoryPredictor maps a vector-valued higher cortical context into a
normalized prediction in a specific sensory encoder's latent space. It has two
heads:

- an embedding head that predicts the expected sensory representation;
- a scalar log-variance head that estimates prediction uncertainty.

The prediction can be packaged as TopDownSensoryPrediction with explicit
modality, target/generated timestamps, source region, encoder ID/version, and
prediction ID. The caller publishes this message to TopDownPredictionBuffer
before the target sensory observation arrives.

Training uses heteroscedastic normalized cosine error:

    L = 0.5 * (error * exp(-log_variance) + log_variance)

where error is normalized cosine distance in [0, 1]. The uncertainty head
therefore learns to modulate the contribution of mismatches. The exported
confidence is sigmoid(-log_variance), a bounded precision proxy.

## Boundaries and next integration

- The module does not decide what the higher cortex should predict. It maps a
  caller-supplied cortical context into an encoder-specific latent prediction.
- It must be trained on paired cortical-context / sensory-target examples.
- The confidence output is not calibrated merely because it is bounded; use
  held-out calibration before interpreting it quantitatively.
- A different encoder ID/version or latent dimension requires a compatible
  prediction head or retraining.
- This is an engineering predictive head, not a biologically validated
  cortical microcircuit.
