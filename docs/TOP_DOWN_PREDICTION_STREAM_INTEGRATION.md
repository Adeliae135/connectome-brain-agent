# Top-down prediction feedback in the adaptive sensory stream

SensoryStreamRuntime optionally accepts a TopDownPredictionBuffer. Higher
cortical circuitry publishes a prediction before the target sensory
observation. After sensory encoding, the runtime matches and consumes the
prediction and exposes SensoryPredictionError values in
SensoryStreamStep.prediction_errors.

The precision-weighted mismatch is cached by modality and encoder ID/version.
It is supplied to the adaptive processing controller on the next cycle. When
temporal and top-down prediction errors are both available, the larger
normalized error is used. A caller-provided score_provider value takes
precedence, allowing explicit external calibration or control.

Predictions are never reused or compared across encoder versions. The
capture-cadence scheduler remains intact: this error can affect later
processing/capture decisions, not the capture that produced the observation.

The runtime does not generate predictions. A higher cortical module must
publish them. Cosine error is a latent representation mismatch, not semantic
surprise or causal understanding; confidence requires calibration.
