# Gated Cortical Associative Memory Attention

## Purpose

This stage connects the expandable hippocampal-to-cortical associative store to
active cortical computation. The attention module retrieves a value vector from
the persistent key/value associations, computes a learned scalar relevance
gate, bounds the recalled vector norm relative to the active representation,
and injects it as a residual.

## Runtime path

1. NREM replay consolidates distinct episodic traces into
   `CorticalAssociativeMemoryState`.
2. `ContinuousBrainLifecycleRuntime` supplies that state to agent steps.
3. `FullConnectomeAGIAgent` passes it into each active
   `HemisphericDualCortex` invocation, including iterative cortical loops and
   language-token processing.
4. `CorticalMemoryAttention` retrieves the most relevant association and
   computes `query + gate * bounded_recall`.
5. The fused representation continues through cortical sparsification and the
   downstream world-model/action pathway.

## Properties

- Empty memory is an exact identity operation.
- The gate is trainable and initialized to 0.05; it is not a calibrated
  probability or evidence that retrieved content is relevant.
- Retrieved context is norm-bounded relative to the current query.
- Retrieval remains differentiable with respect to the query and gate
  parameters; stored associative memory is runtime state, not an optimizer
  parameter.
- Optional top-k and temperature settings control associative retrieval.
- The lifecycle checkpoint already stores the associative memory state; the
  attention module's learned parameters are part of the cortical model
  checkpoint.

## Boundaries and evaluation

The associative store contains embedding-space associations, not verified
semantic facts. Norm bounding limits magnitude, not correctness. This change
connects the mechanism to current agent execution but does not establish
semantic understanding or biological equivalence.

Evaluation should compare memory-enabled and disabled runs on retrieval
precision, task accuracy, conflict sensitivity, latency, memory overhead, and
gradient behavior. The current implementation does not yet learn a dedicated
retrieval relevance objective from task outcomes.
