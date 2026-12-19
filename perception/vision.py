"""Trainable visual representation learning from raw screen/camera frames.

The preprocessing contract is intentionally strict: channel order and tensor
layout must be explicit or unambiguous. No pretrained model or random feature
projection is used.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping

import torch
from torch import nn
from torch.nn import functional as F

from .contracts import SensorBatch, SensorModality


@dataclass(frozen=True, slots=True)
class VisionEmbeddingBatch:
    screen: torch.Tensor | None
    camera: torch.Tensor | None
    source_sequences: tuple[tuple[str, int, str], ...]
    source_timestamp_ns: int


class FramePreprocessor:
    """Convert uint8 HWC/CHW or float32 HWC/CHW frames to normalized RGB BCHW."""

    def __init__(self, image_size: int = 64) -> None:
        if isinstance(image_size, bool) or not isinstance(image_size, int) or image_size < 16:
            raise ValueError("image_size must be an integer >= 16")
        self.image_size = image_size

    def __call__(self, frame: Any, metadata: Mapping[str, Any] | None = None) -> torch.Tensor:
        metadata = metadata or {}
        if isinstance(frame, torch.Tensor):
            tensor = frame.detach()
        else:
            try:
                import numpy as np
            except ImportError as exc:
                raise RuntimeError("NumPy is required to preprocess array frames") from exc
            if not isinstance(frame, np.ndarray):
                raise TypeError("frame must be a NumPy array or torch.Tensor")
            tensor = torch.from_numpy(np.ascontiguousarray(frame))

        if tensor.ndim != 3:
            raise ValueError("a frame must have exactly three dimensions")
        if tensor.shape[-1] in (3, 4) and tensor.shape[0] not in (3, 4):
            tensor = tensor[..., :3].permute(2, 0, 1)
        elif tensor.shape[0] in (3, 4) and tensor.shape[-1] not in (3, 4):
            tensor = tensor[:3, ...]
        else:
            raise ValueError("ambiguous frame layout; expected HWC or CHW with 3/4 channels")

        channel_order = metadata.get("channel_order")
        if channel_order not in ("RGB", "BGR"):
            raise ValueError("metadata.channel_order must explicitly be RGB or BGR")

        if tensor.dtype == torch.uint8:
            tensor = tensor.to(dtype=torch.float32).div_(255.0)
        elif tensor.is_floating_point():
            tensor = tensor.to(dtype=torch.float32)
            if not torch.isfinite(tensor).all():
                raise ValueError("frame contains non-finite values")
            if tensor.numel() and (tensor.min().item() < 0.0 or tensor.max().item() > 1.0):
                raise ValueError("floating-point frames must be normalized to [0, 1]")
        else:
            raise TypeError("frame dtype must be uint8 or floating point")

        if channel_order == "BGR":
            tensor = tensor[[2, 1, 0], :, :]
        tensor = F.interpolate(tensor.unsqueeze(0), size=(self.image_size, self.image_size),
                                mode="bilinear", align_corners=False)
        return tensor.contiguous()


class SelfSupervisedVisionEncoder(nn.Module):
    """Convolutional visual autoencoder trained without semantic labels.

    The latent vector is the visual representation. Reconstruction is a
    self-supervised training signal, not evidence of semantic understanding.
    """

    def __init__(self, embedding_dim: int = 256, image_size: int = 64) -> None:
        super().__init__()
        if isinstance(embedding_dim, bool) or not isinstance(embedding_dim, int) or embedding_dim <= 0:
            raise ValueError("embedding_dim must be a positive integer")
        if isinstance(image_size, bool) or not isinstance(image_size, int) or image_size < 16 or image_size % 16:
            raise ValueError("image_size must be a positive multiple of 16")
        self.embedding_dim = embedding_dim
        self.image_size = image_size
        self.encoder = nn.Sequential(
            nn.Conv2d(3, 32, 4, stride=2, padding=1), nn.GELU(),
            nn.Conv2d(32, 64, 4, stride=2, padding=1), nn.GELU(),
            nn.Conv2d(64, 128, 4, stride=2, padding=1), nn.GELU(),
            nn.Conv2d(128, 192, 4, stride=2, padding=1), nn.GELU(),
            nn.AdaptiveAvgPool2d((1, 1)), nn.Flatten(), nn.Linear(192, embedding_dim),
        )
        self.decoder_seed = nn.Linear(embedding_dim, 192 * 4 * 4)
        self.decoder = nn.Sequential(
            nn.ConvTranspose2d(192, 128, 4, stride=2, padding=1), nn.GELU(),
            nn.ConvTranspose2d(128, 64, 4, stride=2, padding=1), nn.GELU(),
            nn.ConvTranspose2d(64, 32, 4, stride=2, padding=1), nn.GELU(),
            nn.ConvTranspose2d(32, 3, 4, stride=2, padding=1), nn.Sigmoid(),
        )

    def encode(self, images: torch.Tensor) -> torch.Tensor:
        self._validate_images(images)
        return self.encoder(images)

    def forward(self, images: torch.Tensor) -> dict[str, torch.Tensor]:
        latent = self.encode(images)
        reconstruction = self.decoder(self.decoder_seed(latent).reshape(-1, 192, 4, 4))
        if reconstruction.shape[-2:] != images.shape[-2:]:
            reconstruction = F.interpolate(reconstruction, size=images.shape[-2:],
                                            mode="bilinear", align_corners=False)
        return {"embedding": latent, "reconstruction": reconstruction}

    @staticmethod
    def _validate_images(images: torch.Tensor) -> None:
        if not isinstance(images, torch.Tensor) or images.ndim != 4:
            raise TypeError("images must be a BCHW torch.Tensor")
        if images.shape[1] != 3 or not images.is_floating_point():
            raise ValueError("images must be floating-point BCHW RGB tensors")
        if not torch.isfinite(images).all():
            raise ValueError("images contain non-finite values")
        if images.numel() and (images.min().item() < 0 or images.max().item() > 1):
            raise ValueError("images must be normalized to [0, 1]")


class VisionSensorEncoder:
    """Encode the latest valid screen and camera packets from a SensorBatch."""

    def __init__(self, model: SelfSupervisedVisionEncoder, *,
                 image_size: int = 64, device: str | torch.device = "cpu") -> None:
        self.model = model
        self.preprocess = FramePreprocessor(image_size)
        self.device = torch.device(device)
        self.model.to(self.device)
        self.model.eval()

    @torch.no_grad()
    def encode(self, batch: SensorBatch) -> VisionEmbeddingBatch:
        if not isinstance(batch, SensorBatch):
            raise TypeError("batch must be a SensorBatch")
        encoded: dict[SensorModality, torch.Tensor | None] = {
            SensorModality.SCREEN: None, SensorModality.CAMERA: None,
        }
        sequences = []
        latest: dict[SensorModality, SensorPacket] = {}
        for packet in batch.packets:
            sequences.append((packet.modality.value, packet.sequence, packet.status.value))
            if packet.modality not in encoded or not packet.is_valid:
                continue
            previous = latest.get(packet.modality)
            if previous is None or (packet.timestamp_ns, packet.sequence) > (
                previous.timestamp_ns, previous.sequence
            ):
                latest[packet.modality] = packet
        for modality, packet in latest.items():
            image = self.preprocess(packet.payload, packet.metadata).to(self.device)
            encoded[modality] = self.model.encode(image).squeeze(0).detach()
        return VisionEmbeddingBatch(
            screen=encoded[SensorModality.SCREEN],
            camera=encoded[SensorModality.CAMERA],
            source_sequences=tuple(sequences),
            source_timestamp_ns=batch.timestamp_ns,
        )


def reconstruction_loss(images: torch.Tensor, output: Mapping[str, torch.Tensor]) -> torch.Tensor:
    """Pixel reconstruction objective for unlabeled visual pretraining."""
    if "reconstruction" not in output:
        raise KeyError("model output must contain reconstruction")
    reconstruction = output["reconstruction"]
    if reconstruction.shape != images.shape:
        raise ValueError("reconstruction shape must match input images")
    return F.mse_loss(reconstruction, images)


__all__ = ["FramePreprocessor", "SelfSupervisedVisionEncoder",
           "VisionEmbeddingBatch", "VisionSensorEncoder", "reconstruction_loss"]
