"""Contracts for converting raw timestamped sensor packets into model inputs.

No default encoder is provided: raw camera/audio/screen payloads must not be
silently replaced with random projections or zero-valued observations.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Protocol, runtime_checkable

from .contracts import SensorBatch


@dataclass(frozen=True, slots=True)
class SensorEmbeddingBatch:
    """Model-ready modality embeddings and their source-batch provenance.

    An unavailable modality is represented by None, not a fabricated zero
    vector. The daemon skips cross-modal action inference until the configured
    encoder can supply all required model inputs.
    """

    screen: Any | None
    camera: Any | None
    audio: Any | None
    source_timestamp_ns: int
    source_sequences: tuple[tuple[str, int, str], ...]

    def __post_init__(self) -> None:
        if self.source_timestamp_ns < 0:
            raise ValueError("source_timestamp_ns must be non-negative")


@runtime_checkable
class SensorBatchEncoder(Protocol):
    """Encode raw packet payloads while respecting validity and timestamps."""

    def encode(self, batch: SensorBatch) -> SensorEmbeddingBatch:
        """Return model inputs; raise when the batch cannot be encoded safely."""
        ...


__all__ = ["SensorBatchEncoder", "SensorEmbeddingBatch"]
