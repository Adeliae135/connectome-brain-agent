"""Contracts for top-down sensory predictions and bottom-up error signals.

Higher cortical systems can publish an expected sensory representation for a
specific modality, encoder version, and observation timestamp. The sensory
side compares that prediction with the actual encoded signal and returns an
explicit error message for downstream adaptation and learning.
"""
from __future__ import annotations

from dataclasses import dataclass
import math

import torch
import torch.nn.functional as F

from .sensory_cortex import EncodedSensorySignal
from .contracts import SensorModality


@dataclass(frozen=True, slots=True)
class TopDownSensoryPrediction:
    modality: SensorModality
    target_timestamp_ns: int
    generated_timestamp_ns: int
    source_region: str
    encoder_id: str
    encoder_version: str
    expected_representation: torch.Tensor
    confidence: float = 1.0

    def __post_init__(self) -> None:
        if not isinstance(self.modality, SensorModality):
            raise TypeError("modality must be a SensorModality")
        for name, value in (
            ("target_timestamp_ns", self.target_timestamp_ns),
            ("generated_timestamp_ns", self.generated_timestamp_ns),
        ):
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise ValueError(f"{name} must be a non-negative integer")
        if not self.source_region.strip() or not self.encoder_id.strip() or not self.encoder_version.strip():
            raise ValueError("source region and encoder identity must be non-empty")
        if self.generated_timestamp_ns > self.target_timestamp_ns:
            raise ValueError("prediction cannot be generated after its target observation")
        if isinstance(self.confidence, bool) or not isinstance(self.confidence, (int, float)):
            raise TypeError("confidence must be numeric")
        if not math.isfinite(float(self.confidence)) or not 0.0 <= self.confidence <= 1.0:
            raise ValueError("confidence must be finite and in [0, 1]")
        vector = self.expected_representation
        if not isinstance(vector, torch.Tensor) or vector.ndim != 1 or vector.numel() == 0:
            raise TypeError("expected_representation must be a non-empty rank-1 tensor")
        if not vector.is_floating_point() or not torch.isfinite(vector).all():
            raise ValueError("expected_representation must contain finite floating-point values")
        if torch.linalg.vector_norm(vector) <= 1e-12:
            raise ValueError("expected_representation must not be a zero vector")
        object.__setattr__(self, "expected_representation", F.normalize(vector.detach().to(dtype=torch.float32, device="cpu"), dim=0))


@dataclass(frozen=True, slots=True)
class SensoryPredictionError:
    modality: SensorModality
    timestamp_ns: int
    source_region: str
    encoder_id: str
    encoder_version: str
    cosine_error: float
    confidence: float
    precision_weighted_error: float


class TopDownSensoryPredictionComparator:
    """Compare higher-area predictions with actual encoder outputs."""

    @staticmethod
    def compare(
        prediction: TopDownSensoryPrediction,
        actual: EncodedSensorySignal,
    ) -> SensoryPredictionError:
        if not isinstance(prediction, TopDownSensoryPrediction):
            raise TypeError("prediction must be TopDownSensoryPrediction")
        if not isinstance(actual, EncodedSensorySignal):
            raise TypeError("actual must be EncodedSensorySignal")
        if prediction.modality is not actual.modality:
            raise ValueError("prediction modality does not match actual signal")
        if prediction.target_timestamp_ns != actual.timestamp_ns:
            raise ValueError("prediction target timestamp does not match actual signal")
        if prediction.encoder_id != actual.encoder_id or prediction.encoder_version != actual.encoder_version:
            raise ValueError("prediction encoder provenance does not match actual signal")
        vector = actual.representation
        if not isinstance(vector, torch.Tensor):
            vector = torch.as_tensor(vector)
        if vector.ndim != 1 or not vector.is_floating_point() or vector.numel() != prediction.expected_representation.numel():
            raise ValueError("actual representation has an incompatible shape or dtype")
        if not torch.isfinite(vector).all() or torch.linalg.vector_norm(vector) <= 1e-12:
            raise ValueError("actual representation must be finite and non-zero")
        expected = prediction.expected_representation.to(device="cpu", dtype=torch.float32)
        observed = F.normalize(vector.detach().to(device="cpu", dtype=torch.float32), dim=0)
        similarity = torch.dot(expected, observed).clamp(-1.0, 1.0)
        error = float(((1.0 - similarity) / 2.0).item())
        confidence = float(prediction.confidence)
        return SensoryPredictionError(
            modality=actual.modality,
            timestamp_ns=actual.timestamp_ns,
            source_region=prediction.source_region,
            encoder_id=actual.encoder_id,
            encoder_version=actual.encoder_version,
            cosine_error=error,
            confidence=confidence,
            precision_weighted_error=error * confidence,
        )


__all__ = [
    "SensoryPredictionError",
    "TopDownSensoryPrediction",
    "TopDownSensoryPredictionComparator",
]
