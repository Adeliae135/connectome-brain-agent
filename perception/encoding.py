"""Contracts for converting raw timestamped sensor packets into model inputs.

No default encoder is provided: raw camera/audio/screen payloads must not be
silently replaced with random projections or zero-valued observations. A
trained or explicitly engineered encoder is injected by the application.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Protocol, runtime_checkable

from .contracts import SensorBatch


@dataclass(frozen=True, slots=True)
class SensorEmbeddingBatch:
    """Three model-ready modality embeddings plus source-batch provenance."""

    screen: Any
    camera: Any
    audio: Any
    source_timestamp_ns: int
    source_sequences: tuple[tuple[str, int, str], ...]

    def __post_init__(self) -> None:
        if self.source_timestamp_ns < 0:
            raise ValueError("source_timestamp_ns must be non-negative")
        if any(value is None for value in (self.screen, self.camera, self.audio)):
            raise ValueError("all modality embeddings must be explicit; missing data is not zero")


@runtime_checkable
class SensorBatchEncoder(Protocol):
    """Encode raw packet payloads while respecting validity and timestamps."""

    def encode(self, batch: SensorBatch) -> SensorEmbeddingBatch:
        """Return model inputs; raise when the batch cannot be encoded safely."""
        ...


__all__ = ["SensorBatchEncoder", "SensorEmbeddingBatch"]
