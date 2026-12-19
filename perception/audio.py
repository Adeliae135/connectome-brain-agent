"""Self-supervised audio representation learning from raw PCM waveform windows."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping

import torch
from torch import nn
from torch.nn import functional as F

from .contracts import SensorBatch, SensorModality


@dataclass(frozen=True, slots=True)
class AudioEmbeddingBatch:
    audio: torch.Tensor | None
    source_sequences: tuple[tuple[str, int, str], ...]
    source_timestamp_ns: int
    source_sample_rate_hz: int | None


class AudioPreprocessor:
    """Convert PCM to mono, resample, and crop/pad to [1, window_samples]."""

    def __init__(self, sample_rate_hz: int = 16000, window_samples: int = 16000) -> None:
        if isinstance(sample_rate_hz, bool) or not isinstance(sample_rate_hz, int) or sample_rate_hz <= 0:
            raise ValueError("sample_rate_hz must be a positive integer")
        if isinstance(window_samples, bool) or not isinstance(window_samples, int) or window_samples < 256:
            raise ValueError("window_samples must be an integer >= 256")
        self.sample_rate_hz = sample_rate_hz
        self.window_samples = window_samples

    def __call__(self, waveform: Any, metadata: Mapping[str, Any] | None = None) -> torch.Tensor:
        metadata = metadata or {}
        source_rate = metadata.get("sample_rate_hz")
        if isinstance(source_rate, bool) or not isinstance(source_rate, int) or source_rate <= 0:
            raise ValueError("metadata.sample_rate_hz must be a positive integer")
        if isinstance(waveform, torch.Tensor):
            samples = waveform.detach()
        else:
            try:
                import numpy as np
            except ImportError as exc:
                raise RuntimeError("NumPy is required to preprocess audio arrays") from exc
            if not isinstance(waveform, np.ndarray):
                raise TypeError("waveform must be a NumPy array or torch.Tensor")
            samples = torch.from_numpy(np.ascontiguousarray(waveform))
        if samples.ndim == 2:
            layout = metadata.get("channel_layout", "samples_channels")
            if layout == "channels_samples":
                samples = samples.mean(dim=0)
            elif layout == "samples_channels":
                samples = samples.mean(dim=1)
            else:
                raise ValueError("channel_layout must be samples_channels or channels_samples")
        elif samples.ndim != 1:
            raise ValueError("waveform must be one-dimensional or a two-dimensional channel array")
        if samples.numel() == 0:
            raise ValueError("waveform cannot be empty")
        if samples.dtype == torch.uint8:
            samples = (samples.to(torch.float32) - 128.0) / 128.0
        elif samples.dtype in (torch.int16, torch.int32, torch.int64):
            info = torch.iinfo(samples.dtype)
            samples = samples.to(torch.float32) / float(max(abs(info.min), info.max))
        elif samples.is_floating_point():
            samples = samples.to(torch.float32)
        else:
            raise TypeError("waveform dtype must be uint8, signed integer PCM, or floating point")
        if not torch.isfinite(samples).all():
            raise ValueError("waveform contains non-finite values")
        if samples.abs().max().item() > 1.0001:
            raise ValueError("floating-point waveform samples must be normalized to [-1, 1]")
        samples = samples.reshape(1, 1, -1)
        if source_rate != self.sample_rate_hz:
            target_length = max(1, round(samples.shape[-1] * self.sample_rate_hz / source_rate))
            samples = F.interpolate(samples, size=target_length, mode="linear", align_corners=False)
        if samples.shape[-1] >= self.window_samples:
            samples = samples[..., :self.window_samples]
        else:
            samples = F.pad(samples, (0, self.window_samples - samples.shape[-1]))
        return samples.squeeze(0).contiguous()


class SelfSupervisedAudioEncoder(nn.Module):
    """1D convolutional waveform autoencoder with a compact latent embedding."""

    def __init__(self, embedding_dim: int = 256, window_samples: int = 16000) -> None:
        super().__init__()
        if isinstance(embedding_dim, bool) or not isinstance(embedding_dim, int) or embedding_dim <= 0:
            raise ValueError("embedding_dim must be a positive integer")
        if isinstance(window_samples, bool) or not isinstance(window_samples, int) or window_samples < 256:
            raise ValueError("window_samples must be an integer >= 256")
        self.embedding_dim = embedding_dim
        self.window_samples = window_samples
        self.encoder = nn.Sequential(
            nn.Conv1d(1, 32, 9, stride=4, padding=4), nn.GELU(),
            nn.Conv1d(32, 64, 9, stride=4, padding=4), nn.GELU(),
            nn.Conv1d(64, 128, 9, stride=4, padding=4), nn.GELU(),
            nn.AdaptiveAvgPool1d(16), nn.Flatten(), nn.Linear(128 * 16, embedding_dim),
        )
        self.decoder = nn.Sequential(
            nn.Linear(embedding_dim, 512), nn.GELU(),
            nn.Linear(512, window_samples), nn.Tanh(),
        )

    def encode(self, waveforms: torch.Tensor) -> torch.Tensor:
        self._validate_waveforms(waveforms)
        return self.encoder(waveforms)

    def forward(self, waveforms: torch.Tensor) -> dict[str, torch.Tensor]:
        embedding = self.encode(waveforms)
        return {"embedding": embedding, "reconstruction": self.decoder(embedding).unsqueeze(1)}

    def _validate_waveforms(self, waveforms: torch.Tensor) -> None:
        if not isinstance(waveforms, torch.Tensor) or waveforms.ndim != 3:
            raise TypeError("waveforms must be a [batch, 1, samples] tensor")
        if waveforms.shape[1] != 1 or waveforms.shape[2] != self.window_samples:
            raise ValueError("waveforms have an invalid channel count or window length")
        if not waveforms.is_floating_point() or not torch.isfinite(waveforms).all():
            raise ValueError("waveforms must contain finite floating-point samples")
        if waveforms.numel() and waveforms.abs().max().item() > 1.0001:
            raise ValueError("waveforms must be normalized to [-1, 1]")


def audio_reconstruction_loss(
    waveforms: torch.Tensor, output: Mapping[str, torch.Tensor], *, spectral_weight: float = 0.1
) -> torch.Tensor:
    """Waveform MSE plus multi-resolution log-magnitude STFT reconstruction loss."""
    if "reconstruction" not in output:
        raise KeyError("model output must contain reconstruction")
    reconstruction = output["reconstruction"]
    if reconstruction.shape != waveforms.shape or waveforms.ndim != 3 or waveforms.shape[1] != 1:
        raise ValueError("waveforms and reconstruction must have identical [batch, 1, samples] shapes")
    if not waveforms.is_floating_point() or not reconstruction.is_floating_point():
        raise TypeError("waveforms and reconstruction must be floating point")
    if not torch.isfinite(waveforms).all() or not torch.isfinite(reconstruction).all():
        raise ValueError("waveforms and reconstruction must be finite")
    if not isinstance(spectral_weight, (int, float)) or spectral_weight < 0:
        raise ValueError("spectral_weight must be non-negative")
    waveform_loss = F.mse_loss(reconstruction, waveforms)
    target, predicted = waveforms[:, 0], reconstruction[:, 0]
    terms = []
    for requested_fft in (256, 512):
        n_fft = min(requested_fft, target.shape[-1])
        if n_fft < 16:
            continue
        hop = max(1, n_fft // 4)
        window = torch.hann_window(n_fft, device=target.device, dtype=target.dtype)
        target_spec = torch.stft(target, n_fft=n_fft, hop_length=hop, window=window, return_complex=True).abs()
        predicted_spec = torch.stft(predicted, n_fft=n_fft, hop_length=hop, window=window, return_complex=True).abs()
        terms.append(F.l1_loss(torch.log1p(predicted_spec), torch.log1p(target_spec)))
    spectral_loss = torch.stack(terms).mean() if terms else waveform_loss.new_zeros(())
    return waveform_loss + float(spectral_weight) * spectral_loss


class AudioSensorEncoder:
    """Encode the latest valid microphone/system-loopback packet, if present."""

    def __init__(self, model: SelfSupervisedAudioEncoder, *, sample_rate_hz: int = 16000,
                 window_samples: int = 16000, device: str | torch.device = "cpu") -> None:
        if model.window_samples != window_samples:
            raise ValueError("model window_samples must match the preprocessor")
        self.model = model
        self.preprocess = AudioPreprocessor(sample_rate_hz, window_samples)
        self.device = torch.device(device)
        self.model.to(self.device)
        self.model.eval()

    @torch.no_grad()
    def encode(self, batch: SensorBatch) -> AudioEmbeddingBatch:
        if not isinstance(batch, SensorBatch):
            raise TypeError("batch must be a SensorBatch")
        modalities = (SensorModality.MICROPHONE, SensorModality.SYSTEM_AUDIO)
        sequences = tuple((p.modality.value, p.sequence, p.status.value) for p in batch.packets)
        candidates = [p for p in batch.packets if p.modality in modalities and p.is_valid]
        if not candidates:
            return AudioEmbeddingBatch(None, sequences, batch.timestamp_ns, None)
        packet = max(candidates, key=lambda p: (p.timestamp_ns, p.sequence))
        waveform = self.preprocess(packet.payload, packet.metadata).unsqueeze(0).to(self.device)
        embedding = self.model.encode(waveform).squeeze(0).detach()
        return AudioEmbeddingBatch(embedding, sequences, batch.timestamp_ns, packet.metadata["sample_rate_hz"])


__all__ = [
    "AudioEmbeddingBatch", "AudioPreprocessor", "AudioSensorEncoder",
    "SelfSupervisedAudioEncoder", "audio_reconstruction_loss",
]
