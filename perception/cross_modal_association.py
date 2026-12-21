"""Timestamp-aware visual/audio associative representation learning.

Pairs are formed only within one recording session and with one-to-one
nearest-time matching. Timestamp coincidence is weak supervision, not proof
of semantic identity; uncertainty reduces pair confidence.
"""
from __future__ import annotations

from bisect import bisect_left
from dataclasses import dataclass
from typing import Mapping

import torch
from torch import nn
from torch.nn import functional as F


@dataclass(frozen=True, slots=True)
class CrossModalPairBatch:
    visual: torch.Tensor
    audio: torch.Tensor
    session_ids: tuple[str, ...]
    visual_timestamps_ns: torch.Tensor
    audio_timestamps_ns: torch.Tensor
    delta_ns: torch.Tensor
    confidence: torch.Tensor

    def __post_init__(self) -> None:
        count = self.visual.shape[0]
        if self.visual.ndim != 2 or self.audio.ndim != 2:
            raise ValueError("visual and audio embeddings must be rank-2 tensors")
        if self.audio.shape[0] != count:
            raise ValueError("visual and audio pair counts must match")
        if any(value.shape != (count,) for value in (
            self.visual_timestamps_ns, self.audio_timestamps_ns,
            self.delta_ns, self.confidence,
        )):
            raise ValueError("pair metadata must have one scalar per pair")
        if len(self.session_ids) != count:
            raise ValueError("session_ids length must match pair count")


def _validate_sequence(name: str, embeddings: torch.Tensor, timestamps: torch.Tensor,
                       uncertainty: torch.Tensor | None) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    if not isinstance(embeddings, torch.Tensor) or embeddings.ndim != 2:
        raise TypeError(f"{name}_embeddings must be a [steps, features] tensor")
    if not embeddings.is_floating_point() or embeddings.shape[0] == 0 or embeddings.shape[1] == 0:
        raise ValueError(f"{name}_embeddings must be non-empty floating-point data")
    if not torch.isfinite(embeddings).all():
        raise ValueError(f"{name}_embeddings contain non-finite values")
    if not isinstance(timestamps, torch.Tensor) or timestamps.ndim != 1:
        raise TypeError(f"{name}_timestamps_ns must be a rank-1 tensor")
    if timestamps.shape[0] != embeddings.shape[0] or timestamps.dtype not in (
        torch.int8, torch.int16, torch.int32, torch.int64, torch.uint8
    ):
        raise ValueError(f"{name}_timestamps_ns must be integer nanoseconds, one per embedding")
    timestamps = timestamps.to(dtype=torch.int64, device="cpu")
    if torch.any(timestamps < 0) or torch.any(timestamps[1:] < timestamps[:-1]):
        raise ValueError(f"{name}_timestamps_ns must be non-negative and monotonically nondecreasing")
    if uncertainty is None:
        uncertainty = torch.zeros_like(timestamps)
    if not isinstance(uncertainty, torch.Tensor) or uncertainty.shape != timestamps.shape:
        raise ValueError(f"{name}_uncertainty_ns must match the timestamp shape")
    if uncertainty.dtype not in (torch.int8, torch.int16, torch.int32, torch.int64, torch.uint8):
        raise TypeError(f"{name}_uncertainty_ns must contain integer nanoseconds")
    uncertainty = uncertainty.to(dtype=torch.int64, device="cpu")
    if torch.any(uncertainty < 0):
        raise ValueError(f"{name}_uncertainty_ns cannot be negative")
    return embeddings.detach().to(device="cpu", dtype=torch.float32), timestamps, uncertainty


def build_cross_modal_pairs(
    sessions: Mapping[str, Mapping[str, torch.Tensor]],
    *,
    tolerance_ns: int,
) -> CrossModalPairBatch:
    """Create one-to-one timestamp pairs without crossing session boundaries.

    Each session mapping requires visual_embeddings, audio_embeddings,
    visual_timestamps_ns and audio_timestamps_ns. Optional uncertainty tensors
    widen the admissible matching interval but reduce the confidence weight.
    """
    if isinstance(tolerance_ns, bool) or not isinstance(tolerance_ns, int) or tolerance_ns < 0:
        raise ValueError("tolerance_ns must be a non-negative integer")
    if not isinstance(sessions, Mapping) or not sessions:
        raise ValueError("sessions must be a non-empty mapping")

    visual_rows, audio_rows, session_ids = [], [], []
    visual_times, audio_times, deltas, confidences = [], [], [], []
    expected_visual_dim = expected_audio_dim = None
    for session_id, payload in sessions.items():
        if not isinstance(session_id, str) or not session_id.strip():
            raise ValueError("session IDs must be non-empty strings")
        if not isinstance(payload, Mapping):
            raise TypeError("each session must map field names to tensors")
        required = ("visual_embeddings", "audio_embeddings",
                    "visual_timestamps_ns", "audio_timestamps_ns")
        if any(key not in payload for key in required):
            raise ValueError(f"session {session_id!r} is missing required fields")
        visual, vt, vu = _validate_sequence(
            "visual", payload["visual_embeddings"], payload["visual_timestamps_ns"],
            payload.get("visual_uncertainty_ns"),
        )
        audio, at, au = _validate_sequence(
            "audio", payload["audio_embeddings"], payload["audio_timestamps_ns"],
            payload.get("audio_uncertainty_ns"),
        )
        if visual.shape[1] <= 0 or audio.shape[1] <= 0:
            raise ValueError("embedding dimensions must be positive")
        if expected_visual_dim is None:
            expected_visual_dim, expected_audio_dim = visual.shape[1], audio.shape[1]
        elif visual.shape[1] != expected_visual_dim or audio.shape[1] != expected_audio_dim:
            raise ValueError("all sessions must use consistent visual and audio embedding dimensions")

        audio_times_list = at.tolist()
        candidates: list[tuple[int, int, int, int, int]] = []
        for vi, timestamp in enumerate(vt.tolist()):
            uncertainty_v = int(vu[vi])
            left = bisect_left(audio_times_list, timestamp)
            lo = left - 1
            hi = left
            while lo >= 0 or hi < len(audio_times_list):
                left_delta = abs(timestamp - audio_times_list[lo]) if lo >= 0 else None
                right_delta = abs(timestamp - audio_times_list[hi]) if hi < len(audio_times_list) else None
                if left_delta is None:
                    ai, delta = hi, right_delta
                    hi += 1
                elif right_delta is None:
                    ai, delta = lo, left_delta
                    lo -= 1
                elif left_delta <= right_delta:
                    ai, delta = lo, left_delta
                    lo -= 1
                else:
                    ai, delta = hi, right_delta
                    hi += 1
                uncertainty_a = int(au[ai])
                allowed = tolerance_ns + uncertainty_v + uncertainty_a
                if delta <= allowed:
                    candidates.append((delta, vi, ai, uncertainty_v, uncertainty_a))
                # Continue until both sides are farther than the maximum
                # possible tolerance for this visual sample.
                next_left = abs(timestamp - audio_times_list[lo]) if lo >= 0 else None
                next_right = abs(timestamp - audio_times_list[hi]) if hi < len(audio_times_list) else None
                next_deltas = [x for x in (next_left, next_right) if x is not None]
                if not next_deltas or min(next_deltas) > tolerance_ns + uncertainty_v + int(au.max()):
                    break

        used_visual: set[int] = set()
        used_audio: set[int] = set()
        for delta, vi, ai, uncertainty_v, uncertainty_a in sorted(candidates):
            if vi in used_visual or ai in used_audio:
                continue
            used_visual.add(vi)
            used_audio.add(ai)
            total_uncertainty = uncertainty_v + uncertainty_a
            scale = max(1, tolerance_ns + total_uncertainty)
            uncertainty_factor = 1.0 / (1.0 + total_uncertainty / max(1, tolerance_ns))
            confidence = uncertainty_factor * torch.exp(torch.tensor(-float(delta) / scale)).item()
            visual_rows.append(visual[vi])
            audio_rows.append(audio[ai])
            session_ids.append(session_id)
            visual_times.append(int(vt[vi]))
            audio_times.append(int(at[ai]))
            deltas.append(delta)
            confidences.append(max(0.0, min(1.0, confidence)))

    if not visual_rows:
        raise ValueError("no visual/audio pairs found within the timestamp tolerance")
    return CrossModalPairBatch(
        visual=torch.stack(visual_rows),
        audio=torch.stack(audio_rows),
        session_ids=tuple(session_ids),
        visual_timestamps_ns=torch.tensor(visual_times, dtype=torch.int64),
        audio_timestamps_ns=torch.tensor(audio_times, dtype=torch.int64),
        delta_ns=torch.tensor(deltas, dtype=torch.int64),
        confidence=torch.tensor(confidences, dtype=torch.float32),
    )


class CrossModalAssociativeEncoder(nn.Module):
    """Project visual and audio features into a normalized shared space."""

    def __init__(self, visual_dim: int, audio_dim: int, shared_dim: int = 128,
                 hidden_dim: int = 256) -> None:
        super().__init__()
        for name, value in (("visual_dim", visual_dim), ("audio_dim", audio_dim),
                            ("shared_dim", shared_dim), ("hidden_dim", hidden_dim)):
            if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
                raise ValueError(f"{name} must be a positive integer")
        self.visual_dim = visual_dim
        self.audio_dim = audio_dim
        self.shared_dim = shared_dim
        self.visual_projection = nn.Sequential(
            nn.Linear(visual_dim, hidden_dim), nn.GELU(),
            nn.Linear(hidden_dim, shared_dim),
        )
        self.audio_projection = nn.Sequential(
            nn.Linear(audio_dim, hidden_dim), nn.GELU(),
            nn.Linear(hidden_dim, shared_dim),
        )

    def forward(self, visual: torch.Tensor, audio: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        if visual.ndim != 2 or visual.shape[1] != self.visual_dim:
            raise ValueError("visual input has an incompatible shape")
        if audio.ndim != 2 or audio.shape[1] != self.audio_dim:
            raise ValueError("audio input has an incompatible shape")
        if visual.shape[0] != audio.shape[0] or visual.shape[0] == 0:
            raise ValueError("visual and audio batches must have the same non-zero size")
        if not torch.isfinite(visual).all() or not torch.isfinite(audio).all():
            raise ValueError("inputs must contain finite values")
        return (
            F.normalize(self.visual_projection(visual), dim=-1),
            F.normalize(self.audio_projection(audio), dim=-1),
        )


def symmetric_association_loss(
    visual_z: torch.Tensor,
    audio_z: torch.Tensor,
    confidence: torch.Tensor | None = None,
    *,
    temperature: float = 0.07,
) -> torch.Tensor:
    """Confidence-weighted bidirectional InfoNCE over paired examples."""
    if visual_z.ndim != 2 or audio_z.ndim != 2 or visual_z.shape != audio_z.shape:
        raise ValueError("projected visual/audio tensors must have identical [batch, shared_dim] shapes")
    batch_size = visual_z.shape[0]
    if batch_size < 2:
        raise ValueError("at least two pairs are required to form in-batch negatives")
    if not 0 < temperature:
        raise ValueError("temperature must be positive")
    if confidence is None:
        confidence = torch.ones(batch_size, device=visual_z.device, dtype=visual_z.dtype)
    if confidence.shape != (batch_size,) or not torch.isfinite(confidence).all():
        raise ValueError("confidence must be a finite scalar per pair")
    confidence = confidence.to(device=visual_z.device, dtype=visual_z.dtype).clamp(0, 1)
    if confidence.sum() <= 0:
        raise ValueError("at least one pair must have positive confidence")
    logits = visual_z @ audio_z.transpose(0, 1) / temperature
    labels = torch.arange(batch_size, device=logits.device)
    visual_to_audio = F.cross_entropy(logits, labels, reduction="none")
    audio_to_visual = F.cross_entropy(logits.transpose(0, 1), labels, reduction="none")
    per_pair = 0.5 * (visual_to_audio + audio_to_visual)
    return (per_pair * confidence).sum() / confidence.sum()


@torch.no_grad()
def cross_modal_retrieval_accuracy(visual_z: torch.Tensor, audio_z: torch.Tensor) -> tuple[float, float]:
    """Return paired top-1 retrieval accuracy in both directions."""
    if visual_z.ndim != 2 or visual_z.shape != audio_z.shape or visual_z.shape[0] < 2:
        raise ValueError("retrieval requires matching [batch, dim] tensors with at least two pairs")
    similarities = visual_z @ audio_z.transpose(0, 1)
    labels = torch.arange(visual_z.shape[0], device=similarities.device)
    return (
        float((similarities.argmax(dim=1) == labels).float().mean()),
        float((similarities.argmax(dim=0) == labels).float().mean()),
    )


__all__ = [
    "CrossModalAssociativeEncoder", "CrossModalPairBatch",
    "build_cross_modal_pairs", "cross_modal_retrieval_accuracy",
    "symmetric_association_loss",
]
