# Lifecycle-managed multimodal and language input

## Purpose

This API combines caller-supplied, already encoded sensory observations with
optional text in one lifecycle-owned agent step. It complements the live
capture path in `SensoryAgentCoordinator.step()`; it does not invoke live
capture or fabricate valid sensor observations.

## Input contract

`ContinuousBrainLifecycleRuntime.step_multimodal()` accepts:

- `signals`: a sequence of `EncodedSensorySignal` values for screen, camera,
  microphone, and system audio;
- `text`: optional natural-language text;
- measured `surprise`, plus the normal lifecycle importance/conflict/urgency
  and provenance fields.

Caller-supplied sensory signals pass through
`SensoryAgentCoordinator.project_signals()`. This uses the same active
encoder descriptor checks, modality/source/sequence metadata, vector shape
validation, and modality-specific projection layers as live capture. The
projection method never calls the stream runtime's `step()`.

Missing channels are zero-filled only as tensor placeholders and are excluded
by an explicit boolean modality mask. Text-only input bypasses the thalamic
sensory gate; no zero channel is marked as a valid observation.

Text is encoded by the agent's existing tokenizer, embedded by
`LanguageCortexIO`, and processed sequentially by the existing oscillatory
SSM. The final token context is fused with any available sensory context before
the normal agent reasoning/action path. `step_text()` is the text-only
convenience method.

## Temporal continuity

The lifecycle now passes its previous sensory representation, previous
prediction, and previous SSM state to the next agent step when that agent
supports the corresponding arguments (`prev_s`, `prev_p`, and `ssm_s`).
After each step, it stores the returned representation, prediction, and SSM
state in `BrainSessionState`.

These values are part of the session checkpoint and are restored with the
cortex state. Callers cannot override lifecycle-managed temporal inputs through
the agent kwargs.

## Plasticity and top-down learning

If a sensory projection plasticity runtime is attached, every supplied signal
still requires explicit `plasticity_dt_ms` and signed `plasticity_modulator`
values. No local plasticity update is silently enabled.

When a top-down learning runtime is configured, sequence-addressed prediction
requests are created from the supplied signals and passed through the existing
agent publication path. The lifecycle and coordinator must share the same
runtime instance.

## Boundaries

- Sensory representations must already be encoded; this API does not add raw
  pixel, camera-frame, microphone-waveform, or system-audio encoders.
- Text tokenization uses the existing byte tokenizer and current language/SSM
  modules; this is not a pretrained language model.
- Text-only steps use the language path and do not invoke live sensory capture.
- Mixed input is currently one synchronized batch/stream per lifecycle step.
- No task-quality or biological-fidelity improvement is claimed by interface
  and regression tests alone.
