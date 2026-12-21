"""Online multimodal event segmentation from shared sensory embeddings.

The segmenter detects statistical change points. A detected boundary is not
evidence of semantic identity, causality, or an objectively meaningful event.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import torch
import torch.nn.functional as F


@dataclass(frozen=True, slots=True)
class SegmentedEvent:
    """Compact summary of one contiguous input segment."""

    start_timestamp_ns: int
    end_timestamp_ns: int
    observation_count: int
    embedding: torch.Tensor
    visual_observation_count: int
    audio_observation_count: int
    mean_prediction_error: Optional[float]
    max_boundary_score: float

    @property
    def duration_ns(self) -> int:
        return self.end_timestamp_ns - self.start_timestamp_ns


class _EventAccumulator:
    def __init__(self, timestamp_ns: int, embedding: torch.Tensor,
                 has_visual: bool, has_audio: bool, prediction_error: Optional[float],
                 boundary_score: float) -> None:
        self.start_timestamp_ns = timestamp_ns
        self.end_timestamp_ns = timestamp_ns
        self.embedding_sum = embedding.clone()
        self.observation_count = 1
        self.visual_observation_count = int(has_visual)
        self.audio_observation_count = int(has_audio)
        self.prediction_error_sum = 0.0 if prediction_error is None else prediction_error
        self.prediction_error_count = int(prediction_error is not None)
        self.max_boundary_score = boundary_score

    @property
    def prototype(self) -> torch.Tensor:
        return F.normalize(self.embedding_sum / self.observation_count, dim=0)

    def append(self, timestamp_ns: int, embedding: torch.Tensor,
               has_visual: bool, has_audio: bool, prediction_error: Optional[float],
               boundary_score: float) -> None:
        self.embedding_sum.add_(embedding)
        self.end_timestamp_ns = timestamp_ns
        self.observation_count += 1
        self.visual_observation_count += int(has_visual)
        self.audio_observation_count += int(has_audio)
        if prediction_error is not None:
            self.prediction_error_sum += prediction_error
            self.prediction_error_count += 1
        self.max_boundary_score = max(self.max_boundary_score, boundary_score)

    def finish(self) -> SegmentedEvent:
        mean_error = (
            self.prediction_error_sum / self.prediction_error_count
            if self.prediction_error_count else None
        )
        return SegmentedEvent(
            start_timestamp_ns=self.start_timestamp_ns,
            end_timestamp_ns=self.end_timestamp_ns,
            observation_count=self.observation_count,
            embedding=F.normalize(
                self.embedding_sum / self.observation_count, dim=0
            ).detach().clone(),
            visual_observation_count=self.visual_observation_count,
            audio_observation_count=self.audio_observation_count,
            mean_prediction_error=mean_error,
            max_boundary_score=self.max_boundary_score,
        )


class MultimodalEventSegmenter:
    """Incrementally segment paired or partially observed sensory embeddings."""

    def __init__(
        self,
        *,
        boundary_threshold: float = 0.35,
        boundary_patience: int = 2,
        min_event_observations: int = 2,
        novelty_weight: float = 0.7,
    ) -> None:
        if not 0.0 < boundary_threshold <= 1.0:
            raise ValueError("boundary_threshold must be in (0, 1]")
        if isinstance(boundary_patience, bool) or not isinstance(boundary_patience, int) or boundary_patience < 1:
            raise ValueError("boundary_patience must be a positive integer")
        if isinstance(min_event_observations, bool) or not isinstance(min_event_observations, int) or min_event_observations < 1:
            raise ValueError("min_event_observations must be a positive integer")
        if not 0.0 <= novelty_weight <= 1.0:
            raise ValueError("novelty_weight must be in [0, 1]")
        self.boundary_threshold = float(boundary_threshold)
        self.boundary_patience = boundary_patience
        self.min_event_observations = min_event_observations
        self.novelty_weight = float(novelty_weight)
        self._current: Optional[_EventAccumulator] = None
        self._pending: list[tuple[int, torch.Tensor, bool, bool, Optional[float], float]] = []
        self._embedding_dim: Optional[int] = None
        self._last_timestamp_ns: Optional[int] = None

    @staticmethod
    def _validate_embedding(name: str, value: Optional[torch.Tensor]) -> Optional[torch.Tensor]:
        if value is None:
            return None
        if not isinstance(value, torch.Tensor) or value.ndim != 1 or value.numel() == 0:
            raise TypeError(f"{name} must be a non-empty rank-1 tensor or None")
        if not value.is_floating_point() or not torch.isfinite(value).all():
            raise ValueError(f"{name} must contain finite floating-point values")
        norm = torch.linalg.vector_norm(value)
        if norm <= 1e-12:
            raise ValueError(f"{name} must not be a zero vector")
        return F.normalize(value.detach().to(device="cpu", dtype=torch.float32), dim=0)

    def _fuse(self, visual: Optional[torch.Tensor],
              audio: Optional[torch.Tensor]) -> torch.Tensor:
        if visual is None and audio is None:
            raise ValueError("at least one modality embedding is required")
        vectors = [value for value in (visual, audio) if value is not None]
        dims = {int(value.numel()) for value in vectors}
        if len(dims) != 1:
            raise ValueError("visual and audio embeddings must have the same shared dimension")
        dimension = dims.pop()
        if self._embedding_dim is None:
            self._embedding_dim = dimension
        elif dimension != self._embedding_dim:
            raise ValueError("embedding dimension cannot change within a stream")
        fused = torch.stack(vectors).mean(dim=0)
        if torch.linalg.vector_norm(fused) <= 1e-12:
            raise ValueError("visual/audio embeddings cancel to a zero fused representation")
        return F.normalize(fused, dim=0)

    def _score(self, embedding: torch.Tensor,
               prediction_error: Optional[float]) -> float:
        assert self._current is not None
        cosine_similarity = torch.dot(self._current.prototype, embedding).clamp(-1.0, 1.0)
        novelty = float((1.0 - cosine_similarity) / 2.0)
        if prediction_error is None:
            return novelty
        return self.novelty_weight * novelty + (1.0 - self.novelty_weight) * prediction_error

    def add(
        self,
        timestamp_ns: int,
        *,
        visual_embedding: Optional[torch.Tensor] = None,
        audio_embedding: Optional[torch.Tensor] = None,
        prediction_error: Optional[float] = None,
    ) -> Optional[SegmentedEvent]:
        """Add one observation; return a completed event when a boundary fires."""
        if isinstance(timestamp_ns, bool) or not isinstance(timestamp_ns, int) or timestamp_ns < 0:
            raise ValueError("timestamp_ns must be a non-negative integer")
        if self._last_timestamp_ns is not None and timestamp_ns < self._last_timestamp_ns:
            raise ValueError("timestamps must be monotonically nondecreasing")
        if prediction_error is not None:
            if isinstance(prediction_error, bool) or not isinstance(prediction_error, (int, float)):
                raise TypeError("prediction_error must be a number or None")
            if not torch.isfinite(torch.tensor(float(prediction_error))) or not 0.0 <= prediction_error <= 1.0:
                raise ValueError("prediction_error must be finite and in [0, 1]")

        visual = self._validate_embedding("visual_embedding", visual_embedding)
        audio = self._validate_embedding("audio_embedding", audio_embedding)
        fused = self._fuse(visual, audio)
        self._last_timestamp_ns = timestamp_ns
        has_visual, has_audio = visual is not None, audio is not None

        if self._current is None:
            self._current = _EventAccumulator(
                timestamp_ns, fused, has_visual, has_audio, prediction_error, 0.0
            )
            return None

        score = self._score(fused, None if prediction_error is None else float(prediction_error))
        item = (timestamp_ns, fused, has_visual, has_audio,
                None if prediction_error is None else float(prediction_error), score)

        if self._current.observation_count < self.min_event_observations or score < self.boundary_threshold:
            for pending in self._pending:
                self._append_item(pending)
            self._pending.clear()
            self._append_item(item)
            return None

        self._pending.append(item)
        if len(self._pending) < self.boundary_patience:
            return None

        completed = self._current.finish()
        first_pending = self._pending[0]
        self._current = _EventAccumulator(*first_pending)
        for pending in self._pending[1:]:
            self._append_item(pending)
        self._pending.clear()
        return completed

    def _append_item(self, item: tuple[int, torch.Tensor, bool, bool, Optional[float], float]) -> None:
        assert self._current is not None
        self._current.append(*item)

    def flush(self) -> Optional[SegmentedEvent]:
        """Finalize the stream, merging an unconfirmed boundary into its event."""
        if self._current is None:
            return None
        for pending in self._pending:
            self._append_item(pending)
        self._pending.clear()
        completed = self._current.finish()
        self._current = None
        self._embedding_dim = None
        self._last_timestamp_ns = None
        return completed

    def reset(self) -> None:
        """Discard the current unfinalized segment and reset stream state."""
        self._current = None
        self._pending.clear()
        self._embedding_dim = None
        self._last_timestamp_ns = None


__all__ = ["MultimodalEventSegmenter", "SegmentedEvent"]
