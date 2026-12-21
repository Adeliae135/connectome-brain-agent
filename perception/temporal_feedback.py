"""Online prediction-error feedback for versioned sensory embeddings.

The predictor is evaluated after an embedding has been produced. Its error is
therefore suitable for adapting subsequent capture/processing decisions, not
for retroactively deciding whether the current raw packet should be encoded.
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import math
from typing import Hashable

import torch
from torch import nn

from .sensory_cortex import EncodedSensorySignal


@dataclass(frozen=True, slots=True)
class TemporalPredictionResult:
    modality: Hashable
    encoder_id: str
    encoder_version: str
    timestamp_ns: int
    ready: bool
    raw_mse: float | None
    normalized_error: float | None


@dataclass
class _PredictionStream:
    encoder_id: str
    encoder_version: str
    context: deque[torch.Tensor]
    last_timestamp_ns: int | None = None


class OnlineTemporalPredictionFeedback:
    """Compute one-step embedding prediction error with bounded per-source state.

    A separately trained TemporalEmbeddingPredictor is required. The model is
    not trained or modified here. One predictor is supplied per modality.
    Encoder identity/version changes reset only that modality's temporal state
    to avoid comparing embeddings from incompatible representation spaces.
    """

    def __init__(
        self,
        predictors: dict[Hashable, nn.Module],
        *,
        context_length: int,
        error_scale: float | dict[Hashable, float],
        device: torch.device | str = "cpu",
    ) -> None:
        if isinstance(context_length, bool) or not isinstance(context_length, int) or context_length <= 0:
            raise ValueError("context_length must be a positive integer")
        if not predictors:
            raise ValueError("at least one modality predictor is required")
        self.predictors = dict(predictors)
        for modality, predictor in self.predictors.items():
            if not isinstance(predictor, nn.Module):
                raise TypeError(f"predictor for {modality!r} must be a torch module")
            if not callable(predictor):
                raise TypeError(f"predictor for {modality!r} must be callable")
        self.device = torch.device(device)
        for predictor in self.predictors.values():
            predictor.to(self.device)
        self.context_length = context_length
        if isinstance(error_scale, dict):
            scales = dict(error_scale)
            if set(scales) != set(self.predictors):
                raise ValueError("error_scale mapping must contain exactly the predictor modalities")
        else:
            scales = {modality: error_scale for modality in self.predictors}
        for modality, scale in scales.items():
            if isinstance(scale, bool) or not isinstance(scale, (int, float)):
                raise TypeError(f"error scale for {modality!r} must be numeric")
            if not math.isfinite(float(scale)) or float(scale) <= 0:
                raise ValueError(f"error scale for {modality!r} must be finite and positive")
        self.error_scales = {key: float(value) for key, value in scales.items()}
        self._streams: dict[Hashable, _PredictionStream] = {}

    def reset(self, modality: Hashable | None = None) -> None:
        """Reset one modality's temporal context or all contexts."""
        if modality is None:
            self._streams.clear()
        else:
            self._streams.pop(modality, None)

    @torch.no_grad()
    def observe(self, signal: EncodedSensorySignal) -> TemporalPredictionResult:
        """Consume one encoded signal and return a score for future scheduling."""
        modality = signal.modality
        if modality not in self.predictors:
            raise KeyError(f"no temporal predictor registered for modality {modality!r}")
        if isinstance(signal.representation, torch.Tensor):
            vector = signal.representation.detach()
        else:
            vector = torch.as_tensor(signal.representation)
        if vector.ndim != 1 or not vector.is_floating_point() or vector.numel() == 0:
            raise ValueError("sensory representation must be a non-empty floating-point vector")
        if not torch.isfinite(vector).all():
            raise ValueError("sensory representation contains non-finite values")

        predictor = self.predictors[modality]
        expected_dim = getattr(predictor, "embedding_dim", None)
        if expected_dim is not None and vector.numel() != expected_dim:
            raise ValueError("sensory embedding dimension does not match predictor")
        stream = self._streams.get(modality)
        if stream is None or (
            stream.encoder_id != signal.encoder_id
            or stream.encoder_version != signal.encoder_version
        ):
            stream = _PredictionStream(
                signal.encoder_id,
                signal.encoder_version,
                deque(maxlen=self.context_length),
            )
            self._streams[modality] = stream
        if stream.last_timestamp_ns is not None and signal.timestamp_ns <= stream.last_timestamp_ns:
            raise ValueError("timestamps must be strictly increasing within each modality stream")
        stream.last_timestamp_ns = signal.timestamp_ns

        current = vector.to(device=self.device, dtype=torch.float32).clone()
        if current.numel() != vector.numel():
            raise ValueError("invalid sensory embedding")
        raw_mse: float | None = None
        normalized: float | None = None
        if len(stream.context) == self.context_length:
            context = torch.stack(tuple(stream.context), dim=0).unsqueeze(0)
            prior_training = predictor.training
            predictor.eval()
            try:
                prediction = predictor(context)
            finally:
                predictor.train(prior_training)
            if not isinstance(prediction, torch.Tensor) or prediction.ndim != 3:
                raise TypeError("temporal predictor must return [batch, horizon, features]")
            if prediction.shape[0] != 1 or prediction.shape[1] < 1 or prediction.shape[2] != current.numel():
                raise ValueError("temporal predictor output has an incompatible shape")
            first_prediction = prediction[0, 0].to(device=self.device, dtype=torch.float32)
            if not torch.isfinite(first_prediction).all():
                raise ValueError("temporal predictor produced non-finite values")
            mse = torch.mean((first_prediction - current) ** 2)
            raw_mse = float(mse.item())
            # Monotonic bounded mapping; error_scale is a calibration parameter,
            # not a claim that the result is a probability.
            normalized = 1.0 - math.exp(-raw_mse / self.error_scales[modality])

        stream.context.append(current)
        return TemporalPredictionResult(
            modality=modality,
            encoder_id=signal.encoder_id,
            encoder_version=signal.encoder_version,
            timestamp_ns=signal.timestamp_ns,
            ready=normalized is not None,
            raw_mse=raw_mse,
            normalized_error=normalized,
        )


__all__ = ["OnlineTemporalPredictionFeedback", "TemporalPredictionResult"]
