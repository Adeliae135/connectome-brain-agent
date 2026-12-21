# Temporal Prediction for Vision and Audio

The temporal predictor operates on learned sensory embeddings rather than raw
pixels or waveform samples. It is modality-agnostic: visual frame embeddings
and audio segment embeddings can each be trained with the same autoregressive
objective, but they must use a fixed encoder version within an experiment.

## Dataset format

Place one `.pt` file per independent recording/session in an input directory.
Each file contains either a floating tensor shaped
`[steps, embedding_dim]` or a mapping with an `embeddings` tensor. For vision,
a step is a frame embedding; for audio, a step is an embedding of one audio
window. Preserve chronological ordering when creating these files.

The trainer splits complete sessions before constructing windows. It never
randomly splits overlapping windows, which would leak near-duplicate temporal
content between training and validation. At least two sufficiently long
sessions are required in each split.

## Training

```bash
python -m training.train_temporal_predictor ./vision_sessions \
  --modality vision --encoder-id vision-checkpoint-v1

python -m training.train_temporal_predictor ./audio_sessions \
  --modality audio --encoder-id audio-checkpoint-v1
```

The model encodes a context with a GRU and autoregressively predicts future
latent vectors. The objective is latent-space MSE. Every run reports a
persistence baseline that repeats the final context embedding. A predictor
that does not beat this baseline has not demonstrated useful temporal
prediction. The checkpoint records encoder identity, session split, seed,
device, software version, horizon and baseline comparison.

## Limits

- This is temporal latent prediction, not semantic understanding, causal
  inference, speech recognition, object tracking or a complete world model.
- The quality of the objective is bounded by the quality and stability of the
  upstream encoder.
- Audio windows must be generated at a consistent sample rate, duration and
  stride. Visual frames must have a consistent capture cadence or explicit
  resampling before sequence construction.
- Temporal alignment between audio and vision is not learned here. Cross-modal
  correspondence is a separate objective and should use timestamp uncertainty,
  not assume that temporal coincidence proves semantic identity.
- Training is offline and is not yet connected to the live perception loop.
