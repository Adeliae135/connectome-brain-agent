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


from collections import defaultdict, deque


class TopDownPredictionBuffer:
    """Bounded per-modality mailbox for predictions awaiting sensory observations.

    Higher cortical code publishes predictions before the target observation.
    Each matching observation consumes its prediction exactly once. Late,
    expired, or incompatible predictions are discarded explicitly.
    """

    def __init__(self, *, max_pending_per_modality: int = 16) -> None:
        if (isinstance(max_pending_per_modality, bool)
                or not isinstance(max_pending_per_modality, int)
                or max_pending_per_modality < 1):
            raise ValueError("max_pending_per_modality must be a positive integer")
        self.max_pending_per_modality = max_pending_per_modality
        self._pending = defaultdict(deque)
        self.discarded_stale = 0
        self.discarded_overflow = 0
        self.discarded_incompatible = 0
        self.compared_count = 0

    def publish(self, prediction: TopDownSensoryPrediction) -> None:
        if not isinstance(prediction, TopDownSensoryPrediction):
            raise TypeError("prediction must be TopDownSensoryPrediction")
        queue = self._pending[prediction.modality]
        if any(item.target_timestamp_ns == prediction.target_timestamp_ns for item in queue):
            raise ValueError("only one pending prediction per modality and target timestamp is allowed")
        if queue and prediction.target_timestamp_ns < queue[-1].target_timestamp_ns:
            raise ValueError("predictions must be published in nondecreasing target timestamp order")
        if len(queue) >= self.max_pending_per_modality:
            queue.popleft()
            self.discarded_overflow += 1
        queue.append(prediction)

    def compare(self, actual: EncodedSensorySignal) -> SensoryPredictionError | None:
        if not isinstance(actual, EncodedSensorySignal):
            raise TypeError("actual must be an EncodedSensorySignal")
        queue = self._pending.get(actual.modality)
        if not queue:
            return None
        while queue and queue[0].target_timestamp_ns < actual.timestamp_ns:
            queue.popleft()
            self.discarded_stale += 1
        if not queue:
            self._pending.pop(actual.modality, None)
            return None
        prediction = queue[0]
        if prediction.target_timestamp_ns > actual.timestamp_ns:
            return None
        queue.popleft()
        if not queue:
            self._pending.pop(actual.modality, None)
        if (prediction.encoder_id, prediction.encoder_version) != (
            actual.encoder_id, actual.encoder_version
        ):
            self.discarded_incompatible += 1
            return None
        try:
            result = TopDownSensoryPredictionComparator.compare(prediction, actual)
        except ValueError:
            self.discarded_incompatible += 1
            return None
        self.compared_count += 1
        return result

    def pending_count(self, modality: SensorModality | None = None) -> int:
        if modality is None:
            return sum(len(queue) for queue in self._pending.values())
        if not isinstance(modality, SensorModality):
            raise TypeError("modality must be a SensorModality or None")
        return len(self._pending.get(modality, ()))

    def clear(self, modality: SensorModality | None = None) -> None:
        if modality is None:
            self._pending.clear()
        elif isinstance(modality, SensorModality):
            self._pending.pop(modality, None)
        else:
            raise TypeError("modality must be a SensorModality or None")


__all__ = [
    "SensoryPredictionError",
    "TopDownSensoryPrediction",
    "TopDownSensoryPredictionComparator",
    "TopDownPredictionBuffer",
]
