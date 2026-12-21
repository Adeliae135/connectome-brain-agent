# Top-down prediction in the online sensory stream

SensoryStreamRuntime optionally accepts a TopDownPredictionBuffer. Higher
cortical code publishes predictions before their target observations are
captured. After the sensory encoder produces an EncodedSensorySignal, the
runtime matches and consumes the prediction and returns its
SensoryPredictionError in SensoryStreamStep.prediction_errors.

The precision-weighted mismatch is cached by modality and encoder ID/version.
It is attached to the next valid packet of the same modality and supplied to
the adaptive sensory processing controller. When both a temporal predictor
and top-down predictor are configured, the larger of their normalized errors
is used as the controller's prediction_error score. An explicit score_provider
value takes precedence.

A prediction is never used before its target timestamp, reused after
consumption, or compared across encoder versions. If the encoder version
changes, cached feedback from the old version is discarded.

This closes the online message loop between higher-area predictions and
sensory processing. It still requires a higher cortical module to generate
the predictions; this runtime does not invent top-down content or establish
semantic interpretation. The cosine error is a latent-space mismatch and
requires calibration before being interpreted as precision-weighted surprise.
