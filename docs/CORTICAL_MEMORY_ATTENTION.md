# Gated Cortical Associative Memory Attention

## Purpose

This stage connects the expandable hippocampal-to-cortical associative store to
active cortical computation. The attention module retrieves a value vector from
persistent key/value associations, applies a learned scalar relevance gate,
bounds the recalled vector norm relative to the active representation, and
injects it as a residual.

## Runtime path

1. NREM replay consolidates distinct episodic traces into
   `CorticalAssociativeMemoryState`.
2. `ContinuousBrainLifecycleRuntime` supplies that state to agent steps.
3. `FullConnectomeAGIAgent` passes it into active
   `HemisphericDualCortex` invocations, including iterative cortical loops and
   language-token processing.
4. `CorticalMemoryAttention` performs confidence-aware retrieval and computes
   `query + gate * bounded_recall`.
5. The fused representation continues through cortical sparsification and the
   downstream world-model/action pathway.

## Retrieval and fail-closed policy

- Stored keys and values retain the canonical `[slots, batch, hidden]` layout;
  retrieval is evaluated independently for each batch stream.
- Only the top-k keys meeting the configurable cosine-similarity floor are
  eligible for retrieval.
- Conflict is a retrieval-weighted pairwise disagreement score between the
  normalized selected value vectors.
- If no key is sufficiently similar, or selected values exceed the configured
  conflict threshold, the retrieved context is exactly zero and no memory
  residual is injected.
- The retrieval report exposes selected slot indices and trace IDs,
  similarities, weights, heuristic confidence, uncertainty, conflict, and the
  accepted flag.
- Confidence is an engineering diagnostic, not a calibrated probability or a
  semantic truth score. Vector disagreement cannot detect contradictions that
  are absent from the representation.
- The attention module retains only detached diagnostics; the active retrieval
  output remains differentiable with respect to the query and gate parameters.

## Properties

- Empty memory is an exact identity operation.
- The gate is trainable and initialized to 0.05.
- Retrieved context is norm-bounded relative to the current query.
- Stored associative memory is runtime state, not an optimizer parameter.
- Similarity floor, conflict threshold, top-k and temperature are configurable.
- The lifecycle checkpoint stores the associative memory state; attention
  parameters are part of the cortical model checkpoint.

## Boundaries and evaluation

The associative store contains embedding-space associations, not verified
semantic facts. Norm bounding and fail-closed retrieval reduce arbitrary memory
injection but do not establish correctness. The confidence score is not
calibrated and should not be interpreted as a probability.

Evaluation should compare memory-enabled and disabled runs on retrieval
precision, task accuracy, conflict sensitivity, false acceptance/rejection,
latency, memory overhead, and gradient behavior. Task-level ablation is required
before claiming improved reasoning or biological fidelity.
