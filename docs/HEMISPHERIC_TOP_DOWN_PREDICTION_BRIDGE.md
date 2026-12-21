# Hemispheric cortical activity to top-down sensory prediction

HemisphericDualCortex can optionally return the concatenated left/right
hemispheric activity that is computed during its ordinary forward pass:

    context = concat(left_activity + 0.5 * left_recurrent_activity,
                     right_activity)

The default forward return remains unchanged. With
return_hemispheric_context=True, the method returns (output, context), or
(output, next_state, context) when return_state=True.

HemisphericPredictionPublisher accepts one context vector for one independent
stream. It selects a modality-specific TopDownSensoryPredictor, checks that
the predictor input dimension matches the hemispheric context and that its
output dimension matches the registered sensory encoder descriptor, then
publishes a timestamped prediction carrying the exact encoder ID/version.

The caller must invoke the publisher using a cortical context that exists
before the target sensory observation. This prevents using the current
observation's encoded representation as its own top-down prediction.

## Current boundaries

- The context is a concatenation of engineering model hemisphere activations,
  not a biologically validated representation of human association cortex.
- One publisher call handles one independent stream. Batched streams are
  rejected to avoid cross-stream prediction collisions in the current
  modality/timestamp mailbox contract.
- Separate modality-specific prediction heads are required.
- The publisher does not train the predictor. Paired cortical-context and
  sensory-target examples must be collected and used by a training workflow.
- This is a concrete model-to-prediction bridge, not semantic understanding.
