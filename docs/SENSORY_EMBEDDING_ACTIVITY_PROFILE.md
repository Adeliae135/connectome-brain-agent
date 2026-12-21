# Real sensory embedding activity profiler

## Purpose

The repeated Dense/CSR/active-feature benchmark used synthetic dense vectors with
controlled zero fractions. This tool measures the actual latent embeddings
produced by the repository's trained self-supervised vision/audio checkpoints
on user-supplied samples.

It is evidence collection only. It does not train models, modify checkpoints,
change sensory execution, or select a sparse dispatch threshold.

## Inputs

The profiler expects checkpoints produced by the existing training commands:

- Vision: `checkpoints/vision_autoencoder.pt`
- Audio: `checkpoints/audio_autoencoder.pt`

The checkpoint must contain `schema_version=1`, `model`, and
`model_config`. Loading uses `torch.load(weights_only=True)`.

Vision input is a directory tree containing PNG/JPEG/BMP/WebP images.
Audio input is a directory tree containing WAV files. The model configuration
and audio sample rate are read from checkpoint metadata.

## Usage

Vision:

```bash
python -m evaluation.sensory_embedding_activity_profile \
  --modality vision \
  --checkpoint checkpoints/vision_autoencoder.pt \
  --input-dir ./datasets/vision_samples \
  --device auto \
  --max-samples 512 \
  --output artifacts/vision-activity.json
```

Audio:

```bash
python -m evaluation.sensory_embedding_activity_profile \
  --modality audio \
  --checkpoint checkpoints/audio_autoencoder.pt \
  --input-dir ./datasets/audio_samples \
  --device auto \
  --max-samples 512 \
  --output artifacts/audio-activity.json
```

Supported devices are CPU, CUDA, and MPS when available.

## Reported metrics

- Exact zero fraction.
- Near-zero fraction at absolute thresholds 1e-8, 1e-6, and 1e-4.
- Mean, standard deviation, mean absolute value, median/p90/p99/max absolute value.
- Mean, median, and p95 active feature counts per sample.
- Checkpoint configuration/training metadata and host/device metadata.

Thresholds are descriptive, not biological firing thresholds and not dispatch
policies. A small latent activation fraction alone does not prove sparse
execution is faster; the projection benchmark must be rerun with the measured
distribution and full index-discovery/gather costs.

## Interpretation boundary

The current vision and audio encoders are reconstruction-trained baselines.
This profiler measures their actual numerical outputs, not semantic quality.
It does not establish that those representations are biologically plausible
or that a sparse representation preserves downstream task performance.
