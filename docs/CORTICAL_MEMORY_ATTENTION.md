# Gated Cortical Associative Memory Attention

## Purpose

This module provides the next integration boundary after hippocampal-to-cortical
consolidation. It retrieves an association from persistent cortical slow memory
and injects it as a gated residual into an active representation.

## Data flow

1. The caller supplies a query embedding and a cortical associative memory state.
2. The consolidator computes an associative recall vector.
3. A learned gate estimates how strongly the recalled vector should influence
   the current representation.
4. The recalled vector is norm-bounded relative to the query before residual
   injection.
5. The output includes gate and scaling diagnostics for evaluation.

The gate is initialized conservatively (0.05). Its parameters are trainable,
but useful behavior requires a training objective and data that reward
appropriate retrieval. Initialization alone does not establish relevance.

## Boundaries

- The memory contains vector key/value associations, not verified semantic facts.
- The gate is a learned relevance mechanism, not a calibrated probability.
- Norm bounding limits injected context magnitude; it does not guarantee that
  recalled content is correct.
- This adapter is not automatically wired into every agent pathway yet. The
  next integration step is to connect it to language processing, recurrent
  cortical state updates, and action evaluation through the lifecycle runtime.
- Evaluation must compare memory-enabled and memory-disabled runs on retrieval
  precision, task accuracy, conflict sensitivity, latency, and memory overhead.


## Agent and lifecycle integration

The follow-up agent integration passes the lifecycle-owned cortical memory state
into three existing pathways when the state is available:

- `forward_language_logits`: each token representation is enriched before
  neuromodulatory and cortical processing.
- `process_text_sequence`: the current generation representation is enriched
  before each recurrent cortical update.
- `FullConnectomeAGIAgent.step`: the thalamic/oscillatory fused state is
  enriched before recurrent cortical processing and world-model action search.

`ContinuousBrainLifecycleRuntime` owns the persistent memory state and routes
it into compatible agent calls. The language wrappers also inject the same state.
Agents that do not expose the attention adapter retain their previous behavior.

This is an integration path, not evidence of improved reasoning. The memory
state is still an associative vector matrix. The gate is not calibrated, and
the current attention path does not independently verify recalled content.
Ablation tests and task-level evaluations are required before claiming gains.
