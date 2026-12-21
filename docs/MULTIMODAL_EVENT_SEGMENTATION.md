# Online Multimodal Event Segmentation

`MultimodalEventSegmenter` converts a stream of timestamped shared-space
visual/audio embeddings into compact contiguous event summaries.

## Input contract

Each call to `add` supplies a non-negative monotonic timestamp and at least
one of:
- `visual_embedding`: one-dimensional vector from the visual projection head.
- `audio_embedding`: one-dimensional vector from the audio projection head.

Both modalities must already use the same learned shared embedding space and
dimension. Available vectors are individually normalized and averaged.
Missing modalities are omitted rather than synthesized. An optional
`prediction_error` is a caller-calibrated scalar in [0, 1].

## Boundary score

The segmenter compares the fused observation with the normalized prototype of
the current event. Cosine novelty is scaled into [0, 1]. If a prediction error
is supplied, the score is:

`novelty_weight * cosine_novelty + (1 - novelty_weight) * prediction_error`.

A boundary is confirmed only after `boundary_patience` consecutive scores
meet or exceed the threshold. An isolated high score is merged back into the
current segment. The first `min_event_observations` samples establish a
baseline before boundaries can be emitted.

## Output and memory use

A completed event contains start/end timestamps, observation count, normalized
mean embedding, visual/audio coverage counts, mean supplied prediction error,
and maximum observed boundary score. The implementation maintains a running
sum and a bounded pending list; it does not retain every raw observation.
Call `flush` at end of stream to finalize the last event. Call `reset` to
discard unfinalized state.

## Scientific limitations

This is a statistical change-point heuristic, not a learned semantic event
parser. A boundary can reflect camera motion, sound-level change, encoder
noise, or other nuisance variation. Temporal co-occurrence and prediction
error do not establish object identity, event meaning, or causal structure.
Threshold calibration, clock alignment, event-level labels, and evaluation
against human annotations are required before making stronger claims.
