# Hemispheric cortical activity to top-down sensory prediction

HemisphericDualCortex can optionally return the concatenated left/right
hemispheric activity computed during its ordinary forward pass:

    context = concat(left_activity + 0.5 * left_recurrent_activity,
                     right_activity)

The default forward return remains unchanged. With
return_hemispheric_context=True, the method returns (output, context), or
(output, next_state, context) when return_state=True.

HemisphericPredictionPublisher accepts one context vector for one independent
stream. It selects a modality-specific TopDownSensoryPredictor, verifies that
the predictor input dimension matches the hemispheric context and that its
output dimension matches the registered sensory encoder descriptor, then
publishes a timestamped prediction carrying the exact encoder ID and version.

The caller must publish from a cortical context that exists before the target
sensory observation. This avoids using the current observation's encoded
representation as its own top-down prediction.

## Boundaries

- The context is an engineering model's hemisphere activation, not a validated
  representation of human association cortex.
- One publisher call handles one independent stream. Batched contexts are
  rejected because the current mailbox contract is modality/timestamp based.
- Separate modality-specific prediction heads are required.
- The publisher does not train the predictor. Paired cortical-context and
  sensory-target examples need a separate training workflow.
- This is a model-to-prediction transport bridge, not semantic understanding.
