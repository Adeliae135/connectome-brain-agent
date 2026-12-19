"""Sequence-level self-supervised prediction for visual embeddings.

This module predicts future latent observations from past visual embeddings.
It deliberately does not claim semantic scene understanding: temporal
predictability is evaluated against a persistence baseline on held-out sessions.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping

import torch
from torch import nn
from torch.nn import functional as F


@dataclass(frozen=True, slots=True)
class TemporalWindowBatch:
    """Context/target windows with session provenance for leakage-safe splits."""

    contexts: torch.Tensor
    targets: torch.Tensor
    session_ids: tuple[str, ...]
    start_indices: tuple[int, ...]

    def __post_init__(self) -> None:
        if self.contexts.ndim != 3 or self.targets.ndim != 3:
            raise ValueError("contexts and targets must have shape [windows, time, features]")
        if self.contexts.shape[0] != self.targets.shape[0]:
            raise ValueError("context and target window counts must match")
        if self.contexts.shape[2] != self.targets.shape[2]:
            raise ValueError("context and target feature dimensions must match")
        if len(self.session_ids) != self.contexts.shape[0]:
            raise ValueError("session_ids length must match window count")
        if len(self.start_indices) != self.contexts.shape[0]:
            raise ValueError("start_indices length must match window count")


def build_temporal_windows(
    sequences: Mapping[str, torch.Tensor],
    *,
    context_length: int,
    horizon: int,
    stride: int = 1,
) -> TemporalWindowBatch:
    """Build windows without crossing session boundaries.

    Each mapping entry is one independent recording/session with shape
    [frames, embedding_dim]. Split session IDs into train/validation sets
    *before* building or assigning windows to avoid adjacent-frame leakage.
    """
    for name, value in (("context_length", context_length), ("horizon", horizon), ("stride", stride)):
        if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
            raise ValueError(f"{name} must be a positive integer")
    if not isinstance(sequences, Mapping) or not sequences:
        raise ValueError("sequences must be a non-empty mapping of session IDs to tensors")

    contexts: list[torch.Tensor] = []
    targets: list[torch.Tensor] = []
    session_ids: list[str] = []
    start_indices: list[int] = []
    feature_dim: int | None = None

    for session_id, sequence in sequences.items():
        if not isinstance(session_id, str) or not session_id.strip():
            raise ValueError("session IDs must be non-empty strings")
        if not isinstance(sequence, torch.Tensor) or sequence.ndim != 2:
            raise TypeError("each sequence must be a [frames, features] torch.Tensor")
        if not sequence.is_floating_point():
            raise TypeError("sequence embeddings must use a floating-point dtype")
        if not torch.isfinite(sequence).all():
            raise ValueError(f"sequence {session_id!r} contains non-finite values")
        if sequence.shape[1] <= 0:
            raise ValueError("embedding dimension must be positive")
        if feature_dim is None:
            feature_dim = sequence.shape[1]
        elif sequence.shape[1] != feature_dim:
            raise ValueError("all sessions must use the same embedding dimension")

        stop = sequence.shape[0] - context_length - horizon + 1
        for start in range(0, max(0, stop), stride):
            contexts.append(sequence[start : start + context_length])
            targets.append(sequence[start + context_length : start + context_length + horizon])
            session_ids.append(session_id)
            start_indices.append(start)

    if not contexts:
        raise ValueError("no windows available; sessions are shorter than context_length + horizon")
    return TemporalWindowBatch(
        contexts=torch.stack(contexts),
        targets=torch.stack(targets),
        session_ids=tuple(session_ids),
        start_indices=tuple(start_indices),
    )


def split_session_ids(
    session_ids: list[str] | tuple[str, ...],
    *,
    validation_fraction: float = 0.2,
    seed: int = 0,
) -> tuple[tuple[str, ...], tuple[str, ...]]:
    """Deterministically split whole sessions, never individual frames/windows."""
    if not 0.0 < validation_fraction < 1.0:
        raise ValueError("validation_fraction must be between 0 and 1")
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise TypeError("seed must be an integer")
    unique = sorted(set(session_ids))
    if len(unique) < 2:
        raise ValueError("at least two distinct sessions are required for a leakage-safe split")
    generator = torch.Generator(device="cpu").manual_seed(seed)
    order = torch.randperm(len(unique), generator=generator).tolist()
    validation_count = min(len(unique) - 1, max(1, round(len(unique) * validation_fraction)))
    validation = tuple(unique[index] for index in order[:validation_count])
    train = tuple(unique[index] for index in order[validation_count:])
    return train, validation


class TemporalVisualPredictor(nn.Module):
    """Autoregressively predict future visual embeddings from a context window."""

    def __init__(self, embedding_dim: int = 256, hidden_dim: int = 256, horizon: int = 4) -> None:
        super().__init__()
        for name, value in (("embedding_dim", embedding_dim), ("hidden_dim", hidden_dim), ("horizon", horizon)):
            if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
                raise ValueError(f"{name} must be a positive integer")
        self.embedding_dim = embedding_dim
        self.hidden_dim = hidden_dim
        self.horizon = horizon
        self.context_encoder = nn.GRU(embedding_dim, hidden_dim, batch_first=True)
        self.predictor = nn.GRU(embedding_dim, hidden_dim, batch_first=True)
        self.output = nn.Linear(hidden_dim, embedding_dim)

    def forward(self, contexts: torch.Tensor) -> torch.Tensor:
        if not isinstance(contexts, torch.Tensor) or contexts.ndim != 3:
            raise TypeError("contexts must be a [batch, time, features] tensor")
        if contexts.shape[1] <= 0 or contexts.shape[2] != self.embedding_dim:
            raise ValueError("contexts have an invalid time or embedding dimension")
        if not contexts.is_floating_point() or not torch.isfinite(contexts).all():
            raise ValueError("contexts must contain finite floating-point embeddings")
        _, hidden = self.context_encoder(contexts)
        decoder_input = contexts[:, -1:, :]
        predictions = []
        for _ in range(self.horizon):
            decoded, hidden = self.predictor(decoder_input, hidden)
            next_embedding = self.output(decoded)
            predictions.append(next_embedding)
            decoder_input = next_embedding
        return torch.cat(predictions, dim=1)


def temporal_prediction_loss(predictions: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    """Mean-squared latent prediction error."""
    if predictions.shape != targets.shape:
        raise ValueError("predictions and targets must have identical shapes")
    if predictions.ndim != 3:
        raise ValueError("predictions and targets must have shape [batch, horizon, features]")
    return F.mse_loss(predictions, targets)


@torch.no_grad()
def persistence_baseline_mse(contexts: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    """MSE of the naive baseline that repeats the last observed embedding."""
    if contexts.ndim != 3 or targets.ndim != 3 or contexts.shape[0] != targets.shape[0]:
        raise ValueError("contexts and targets must be [batch, time, features] tensors")
    if contexts.shape[2] != targets.shape[2] or contexts.shape[1] == 0:
        raise ValueError("context and target feature dimensions must match and context cannot be empty")
    baseline = contexts[:, -1:, :].expand(-1, targets.shape[1], -1)
    return F.mse_loss(baseline, targets)


__all__ = [
    "TemporalWindowBatch",
    "TemporalVisualPredictor",
    "build_temporal_windows",
    "persistence_baseline_mse",
    "split_session_ids",
    "temporal_prediction_loss",
]
