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
from torch import nn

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
    prediction_id: str | None = None
    target_source: str | None = None
    target_sequence: int | None = None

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
        if self.prediction_id is not None and (not isinstance(self.prediction_id, str) or not self.prediction_id.strip()):
            raise ValueError("prediction_id must be a non-empty string when provided")
        if self.generated_timestamp_ns > self.target_timestamp_ns:
            raise ValueError("prediction cannot be generated after its target observation")
        if (self.target_source is None) != (self.target_sequence is None):
            raise ValueError("target_source and target_sequence must be provided together")
        if self.target_source is not None:
            if not isinstance(self.target_source, str) or not self.target_source.strip():
                raise ValueError("target_source must be a non-empty string")
            if (isinstance(self.target_sequence, bool) or not isinstance(self.target_sequence, int)
                    or self.target_sequence < 0):
                raise ValueError("target_sequence must be a non-negative integer")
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
    prediction_id: str | None = None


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
        if prediction.target_source is None:
            if prediction.target_timestamp_ns != actual.timestamp_ns:
                raise ValueError("prediction target timestamp does not match actual signal")
        else:
            if (prediction.target_source, prediction.target_sequence) != (actual.source, actual.sequence):
                raise ValueError("prediction target source/sequence does not match actual signal")
            if actual.timestamp_ns < prediction.target_timestamp_ns:
                raise ValueError("actual signal arrived before the prediction target time")
            if actual.timestamp_ns <= prediction.generated_timestamp_ns:
                raise ValueError("actual signal must occur after prediction generation")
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
            prediction_id=prediction.prediction_id,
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
        for item in queue:
            if (item.target_source is not None and prediction.target_source is not None
                    and item.target_source == prediction.target_source
                    and item.target_sequence == prediction.target_sequence):
                raise ValueError("a prediction for this source sequence is already pending")
            if (item.target_source is None or prediction.target_source is None) and (
                item.target_timestamp_ns == prediction.target_timestamp_ns
            ):
                raise ValueError("only one timestamp-addressed prediction per modality and target timestamp is allowed")
        if queue:
            previous = queue[-1]
            if (previous.target_source is not None and prediction.target_source is not None
                    and previous.target_source == prediction.target_source):
                if prediction.target_sequence < previous.target_sequence:
                    raise ValueError("source-sequence predictions must be published in nondecreasing order")
            elif prediction.target_timestamp_ns < previous.target_timestamp_ns:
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
        prediction = None
        retained = deque()
        for candidate in tuple(queue):
            if candidate.target_source is None:
                if candidate.target_timestamp_ns < actual.timestamp_ns:
                    self.discarded_stale += 1
                    continue
                if candidate.target_timestamp_ns == actual.timestamp_ns and prediction is None:
                    prediction = candidate
                    continue
            else:
                if (candidate.target_source == actual.source
                        and candidate.target_sequence < actual.sequence):
                    self.discarded_stale += 1
                    continue
                if (candidate.target_source == actual.source
                        and candidate.target_sequence == actual.sequence
                        and prediction is None):
                    prediction = candidate
                    continue
            retained.append(candidate)
        queue.clear()
        queue.extend(retained)
        if not queue:
            self._pending.pop(actual.modality, None)
        if prediction is None:
            return None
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


class TopDownSensoryPredictor(nn.Module):
    """Map a higher-level cortical state into a versioned sensory prediction.

    The confidence head is a learned precision proxy. It is not a calibrated
    probability unless separately calibrated on held-out observations.
    """

    def __init__(
        self,
        context_dim: int,
        embedding_dim: int,
        hidden_dim: int | None = None,
    ) -> None:
        super().__init__()
        for name, value in (("context_dim", context_dim), ("embedding_dim", embedding_dim)):
            if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
                raise ValueError(f"{name} must be a positive integer")
        hidden = hidden_dim or max(context_dim, embedding_dim)
        if isinstance(hidden, bool) or not isinstance(hidden, int) or hidden <= 0:
            raise ValueError("hidden_dim must be a positive integer")
        self.context_dim = context_dim
        self.embedding_dim = embedding_dim
        self.hidden_dim = hidden
        self.context = nn.Sequential(
            nn.LayerNorm(context_dim),
            nn.Linear(context_dim, hidden),
            nn.GELU(),
            nn.Linear(hidden, hidden),
            nn.GELU(),
        )
        self.embedding_head = nn.Linear(hidden, embedding_dim)
        self.log_variance_head = nn.Linear(hidden, 1)

    def forward(self, context: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        if not isinstance(context, torch.Tensor) or context.ndim != 2:
            raise TypeError("context must have shape [batch, context_dim]")
        if context.shape[1] != self.context_dim:
            raise ValueError(f"context feature dimension must be {self.context_dim}")
        if not context.is_floating_point() or not torch.isfinite(context).all():
            raise ValueError("context must contain finite floating-point values")
        features = self.context(context)
        prediction = F.normalize(self.embedding_head(features), dim=-1)
        log_variance = self.log_variance_head(features).squeeze(-1).clamp(-8.0, 8.0)
        return prediction, log_variance

    def predict(
        self,
        context: torch.Tensor,
        *,
        modality: SensorModality,
        target_timestamp_ns: int,
        generated_timestamp_ns: int,
        source_region: str,
        encoder_id: str,
        encoder_version: str,
        prediction_id: str,
        target_source: str | None = None,
        target_sequence: int | None = None,
    ) -> TopDownSensoryPrediction:
        """Create one detached prediction message from one cortical context."""
        if not isinstance(context, torch.Tensor) or context.ndim != 1:
            raise TypeError("context must be a rank-1 cortical state vector")
        parameter = next(self.parameters())
        with torch.no_grad():
            embedding, log_variance = self(
                context.to(device=parameter.device, dtype=parameter.dtype).unsqueeze(0)
            )
            confidence = float(torch.sigmoid(-log_variance[0]).item())
        return TopDownSensoryPrediction(
            modality=modality,
            target_timestamp_ns=target_timestamp_ns,
            generated_timestamp_ns=generated_timestamp_ns,
            source_region=source_region,
            encoder_id=encoder_id,
            encoder_version=encoder_version,
            expected_representation=embedding[0].detach().cpu(),
            confidence=confidence,
            prediction_id=prediction_id,
            target_source=target_source,
            target_sequence=target_sequence,
        )


def top_down_prediction_loss(
    predicted: torch.Tensor,
    log_variance: torch.Tensor,
    target: torch.Tensor,
) -> torch.Tensor:
    """Heteroscedastic cosine-error objective for prediction and precision.

    Targets and predictions are normalized before cosine comparison. The
    scalar log-variance head learns to down-weight uncertain mismatches; its
    output still needs held-out calibration before being interpreted as
    biological precision.
    """
    if not all(isinstance(item, torch.Tensor) for item in (predicted, log_variance, target)):
        raise TypeError("predicted, log_variance, and target must be tensors")
    if predicted.ndim != 2 or target.shape != predicted.shape:
        raise ValueError("predicted and target must share [batch, embedding_dim] shape")
    if log_variance.shape not in {(predicted.shape[0],), (predicted.shape[0], 1)}:
        raise ValueError("log_variance must have shape [batch] or [batch, 1]")
    if not predicted.is_floating_point() or not target.is_floating_point() or not log_variance.is_floating_point():
        raise TypeError("prediction, target, and log_variance must be floating point")
    if not torch.isfinite(predicted).all() or not torch.isfinite(target).all() or not torch.isfinite(log_variance).all():
        raise ValueError("prediction loss inputs must be finite")
    if torch.any(torch.linalg.vector_norm(target, dim=-1) <= 1e-12):
        raise ValueError("target embeddings must be non-zero")
    predicted_unit = F.normalize(predicted, dim=-1)
    target_unit = F.normalize(target, dim=-1)
    cosine_error = ((1.0 - F.cosine_similarity(predicted_unit, target_unit, dim=-1)) / 2.0).clamp_min(1e-6)
    log_var = log_variance.reshape(-1).clamp(-8.0, 8.0)
    return (0.5 * (cosine_error * torch.exp(-log_var) + log_var)).mean()


__all__ = [
    "SensoryPredictionError",
    "TopDownSensoryPrediction",
    "TopDownSensoryPredictionComparator",
    "TopDownPredictionBuffer",
    "TopDownSensoryPredictor",
    "top_down_prediction_loss",
]
