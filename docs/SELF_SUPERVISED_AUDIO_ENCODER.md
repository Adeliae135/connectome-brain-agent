# Self-Supervised Audio Encoder

This module adds a trainable audio representation path directly from raw PCM
waveform windows. It does not use pretrained audio encoders, random projections,
transcripts, or semantic labels.

## Input contract

- Payload: NumPy array or torch tensor, mono [samples] or multichannel 2D.
- Two-dimensional input defaults to [samples, channels]; use metadata
  channel_layout="channels_samples" for channel-first data.
- metadata.sample_rate_hz is mandatory and must be a positive integer.
- Supported types: uint8 PCM, signed integer PCM, or normalized floating point.
  Floating point must be finite and within [-1, 1].
- Multichannel audio is downmixed by arithmetic mean.
- Resampling uses linear interpolation as a dependency-light baseline; the
  result is cropped or zero-padded to a fixed window.
- Default target: mono 16 kHz, 1 second (16,000 samples).

The platform microphone and loopback adapters attach sample-rate and channel
metadata. The encoder accepts MICROPHONE and SYSTEM_AUDIO packets but never
substitutes one source for the other.

## Model and objective

SelfSupervisedAudioEncoder is a 1D convolutional waveform autoencoder.
Its latent vector is trained with waveform MSE plus multi-resolution
log-magnitude STFT reconstruction loss. This is a label-free objective; it
does not establish speech recognition, language understanding, speaker
identity, or environmental sound classification.

AudioSensorEncoder selects the latest valid audio packet by timestamp and
sequence, preserves packet provenance, and returns None when audio is missing
or invalid. It is audio-only and does not yet implement the complete
SensorBatchEncoder contract or daemon integration.

## Evaluation boundaries

Linear interpolation is a simple baseline, not a high-quality resampling
filter. Reconstruction can prioritize waveform detail over perceptually
meaningful invariances. Evaluate held-out recordings and downstream
speech/environment tasks before claiming useful audio semantics.

The audio and visual latent spaces are not aligned by this change. Temporal
cross-modal binding, missing-modality-aware fusion, and runtime integration
remain subsequent milestones. Record sample rate, window size, split, seed,
device, optimizer, software versions, and recording provenance per run.
