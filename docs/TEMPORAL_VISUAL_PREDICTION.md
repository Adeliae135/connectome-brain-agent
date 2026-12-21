# Temporal Visual Prediction

This module adds a self-supervised temporal objective on top of the learned
visual embedding baseline.

## Data contract

Each recording/session is a separate tensor with shape
`[frames, embedding_dim]`. Use the same frozen or jointly trained visual
encoder and preprocessing configuration for every session in an experiment.
`build_temporal_windows` creates context/target windows without crossing
session boundaries and records the originating session and start frame.

**Split by session before assigning windows to train and validation.** Do not
randomly split adjacent frames or overlapping windows: that leaks nearly
identical temporal content across the evaluation boundary.
`split_session_ids` provides a deterministic whole-session split.

## Model and objective

`TemporalVisualPredictor` encodes the observed context with a GRU and
autoregressively predicts a configured number of future latent embeddings.
Training uses mean-squared latent prediction error through
`temporal_prediction_loss`.

Always compare against `persistence_baseline_mse`, which repeats the last
observed embedding for every future step. Report both metrics on held-out
sessions and by prediction horizon. A model that does not beat persistence
has not demonstrated useful temporal prediction.

## Scientific boundaries

- This is a temporal representation-learning baseline, not an object tracker,
  scene graph, causal world model, or proof of semantic understanding.
- Latent prediction quality depends on the visual encoder. Pixel-reconstruction
  embeddings may emphasize low-level appearance.
- A low latent MSE alone does not establish perception; evaluate downstream
  change detection, temporal ordering, object/state prediction, and robustness
  on held-out environments before making stronger claims.
- The predictor is not wired into the daemon or action policy. It is an offline
  research/training component until validated.
- Record encoder checkpoint, preprocessing configuration, session split,
  random seed, horizon, optimizer, device, and software versions with each run.
