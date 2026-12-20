# Multimodal experience and hippocampal-to-cortical consolidation

This change extends the continuous lifecycle runtime in three directions:

1. The runtime can accept any non-empty combination of pre-encoded screen, camera, and audio embeddings plus optional text.
2. Text is byte-tokenized, embedded and processed sequentially by the existing language/SSM pathway, then joined with the sensory representation.
3. During sleep, replayed hippocampal associations are transferred into a persistent cortical associative state using sparse associative key/value slot consolidation.

## Multimodal input

`ContinuousBrainLifecycleRuntime.step_multimodal` accepts optional screen, camera, audio embeddings and an optional text string. Sensor embeddings must already be encoded as `[batch, hidden]` tensors. Text is byte-tokenized, embedded by `LanguageCortexIO`, and processed in token order by the oscillatory SSM. Its final contextual vector is added to the sensory-gated representation before the global SSM pass.

`step_text` is the text-only convenience entry point. Missing sensor modalities are masked before thalamic scoring and fusion. Text-only input bypasses the sensory gate rather than fabricating a dummy sensor. The existing three-sensor thalamic parameter schema is unchanged, preserving compatibility with existing model checkpoints.

The runtime now carries previous sensory state, world-model prediction and SSM state into the next agent step, instead of merely storing them. Text is not a fourth thalamic attention channel in this version; it uses the existing language pathway to avoid adding checkpoint-incompatible thalamic parameters.

## Hippocampal-to-cortical transfer

`CortexState.cortical_memory_keys` and `cortical_memory_values` form a per-stream sparse associative memory bank with shape `[batch, slots, hidden]`. Slot IDs prevent repeated sleep cycles from duplicating the same episodic identity. This is distinct from the hippocampal fast-weight matrix.

During NREM-like sleep:
1. The existing replay buffer selects episodic embeddings.
2. `HippocampalEpisodicReplayBuffer` writes the selected patterns into a candidate hippocampal fast-weight state.
3. `HippocampalToCorticalConsolidator` retrieves each replayed association from the candidate hippocampal state.
4. A local key/value consolidation update inserts a new association or adapts an existing slot.
5. During later inference, the cortex scores stored keys against the current query, retrieves only the top four matching values, and adds their weighted signal to the cortical output. Retrieval cost is proportional to the number of stored slots times hidden width, rather than a dense hidden-by-hidden matrix multiply.

The baseline state is cloned before transfer. The consolidator does not mutate the baseline state or hippocampal module parameters. The cortical key/value slots and identities are stored in the session checkpoint, so learned associations survive process restart. They are runtime synaptic state, not new model parameters, so the model state-dict schema remains unchanged.

This is a computational model of systems-level memory transfer, not a validated reproduction of hippocampal sharp-wave ripples, replay sequences, or biological systems consolidation. The current episodic buffer stores independent embedding traces, not ordered event sequences. The cortical associative bank is per runtime stream and grows with distinct consolidated trace IDs; cross-session/global memory sharing and memory compression are not implemented.

## Usage

```python
result = runtime.step_multimodal(
    screen_embedding=screen_embedding,
    camera_embedding=camera_embedding,
    audio_embedding=audio_embedding,
    text="The user is opening the settings panel.",
    surprise=measured_prediction_error,
    importance=0.8,
    conflict=0.1,
    urgency=0.0,
    provenance="desktop-session:frame-204",
)

# Text-only interaction:
result = runtime.step_text(
    "Summarize the current task state.",
    surprise=measured_prediction_error,
    provenance="conversation:turn-18",
)
```

## Scientific and engineering limitations

- The screen/camera/audio embeddings remain caller-provided. This does not add trained raw-pixel or raw-waveform encoders.
- Byte-token embeddings and the current SSM are a small language pathway, not a pretrained language model and not evidence of broad language competence.
- The cortical slot update is an engineering local-plasticity rule. Its adaptation rate is configurable and its effects must be evaluated on held-out recall/generalization tasks.
- The current transfer stores associations from an input key to a hippocampally retrieved value. It does not yet represent temporal episode order, semantic abstraction, or causal structure.
- The cortical memory state is per stream. A future shared-memory design must define isolation, consolidation and interference semantics explicitly.
- No task-quality improvement, energy reduction, or hardware speedup is claimed by unit tests.


## Confidence-aware cortical retrieval

Cortical inference now uses a separate retrieval function that reports the
selected slot identities, cosine similarities, retrieval weights, a heuristic
confidence score, uncertainty, and vector-level disagreement between retrieved
values.

A retrieved context is injected only when at least one key reaches the
configured cosine-similarity floor and the selected values do not exceed the
configured disagreement limit. The current agent defaults are a minimum cosine
similarity of 0.20 and a maximum value-disagreement score of 0.60. The top-four
limit remains unchanged.

The confidence value is an engineering diagnostic, not a calibrated probability
and not a claim that a recalled association is factually correct. The conflict
score measures disagreement between retrieved value vectors; it cannot detect
semantic contradictions unless the representation itself encodes them. Slot
IDs preserve the identity of the contributing episodic traces, but this version
does not yet persist human-readable source, timestamp, or evidence-span metadata.

The retrieval path is designed to fail closed: no sufficiently similar match,
or excessive disagreement between selected values, produces a zero memory
context rather than injecting an arbitrary association. Tests compare empty,
irrelevant, consistent, and conflicting memory cases. Task-level evaluation
against memory-disabled baselines is still required before claiming a reasoning
or accuracy improvement.
