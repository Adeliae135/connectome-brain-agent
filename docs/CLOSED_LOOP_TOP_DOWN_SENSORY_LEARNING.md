# Closed-loop top-down sensory prediction learning

## Data path

The online path is an explicit two-phase interface:

1. A higher cortical caller supplies its current context vector to
   TopDownSensoryLearningRuntime.publish().
2. The runtime selects a predictor registered for the exact sensory modality,
   encoder ID, and encoder version, then publishes a timestamped prediction
   into a bounded TopDownPredictionBuffer.
3. SensoryStreamRuntime encodes the later observation through SensoryCortex.
4. The learning runtime matches the observation by modality, target timestamp,
   and encoder provenance.
5. The exact original cortical context and actual encoded representation form
   a training pair. The predictor and its optimizer are updated online.
6. The resulting SensoryPredictionError is returned in SensoryStreamStep and
   its precision-weighted magnitude is exposed as a plasticity salience value.

A caller can publish a prediction before invoking the sensory stream:

    learning = TopDownSensoryLearningRuntime(learning_rate=1e-3)
    learning.register_predictor(
        SensorModality.SCREEN,
        encoder_id="vision-latent",
        encoder_version="v1",
        context_dim=cortex.hidden_dim,
        embedding_dim=vision_encoder.output_dim,
    )
    learning.publish(
        higher_cortical_state,
        modality=SensorModality.SCREEN,
        target_timestamp_ns=next_frame_timestamp_ns,
        generated_timestamp_ns=current_timestamp_ns,
        source_region="association_cortex",
        encoder_id="vision-latent",
        encoder_version="v1",
        prediction_id="screen-frame-00042",
    )

    sensory_stream = SensoryStreamRuntime(
        adapter, sensory_cortex, processing_controller,
        top_down_learning_runtime=learning,
    )
    result = sensory_stream.step()

The observation returned by the stream includes prediction_errors,
prediction_learning, and plasticity_modulators. The positive
plasticity_modulator is a precision-weighted prediction-error magnitude; a
caller may pass it explicitly as the local-plasticity runtime's third-factor
input when that learning policy is desired.

## Contracts and lifecycle

- Predictors are isolated by modality and exact encoder ID/version. An encoder
  version change requires registering and training a compatible predictor.
- Prediction and target timestamps must match exactly. Stale, incompatible,
  and overflowed pairs are discarded rather than silently paired.
- Pending context storage is bounded by the prediction buffer capacity.
- Predictor weights and optimizer state are exposed through state_dict() and
  load_state_dict(). Pending predictions are intentionally cleared on restore;
  publish fresh predictions after restoring to avoid pairing across a restart.
- The learning runtime is opt-in. Existing sensory streams using only a
  TopDownPredictionBuffer retain comparison-only behavior.
- This runtime does not capture cortical context automatically. The higher
  cortical caller owns context selection and prediction timing.

## Learning and biological interpretation

The predictor uses the existing heteroscedastic normalized cosine objective.
Its optimizer updates only the top-down predictor, not the sensory encoder,
cortical expert weights, or local-plasticity traces.

The exposed plasticity value is a non-negative error-magnitude/salience signal.
It is not a signed reward, dopamine estimate, or biological third factor. The
caller remains responsible for deciding whether and how that signal should be
combined with other modulators before passing it to CorticalPlasticityRuntime.

This is an engineering closed loop, not proof of semantic prediction,
biological cortical fidelity, or reduced computation. The next evaluation
should compare predictor-enabled and disabled runs on held-out sessions,
prediction error over time, downstream task performance, predictor update
cost, sensory encoder cost, and total end-to-end latency.
