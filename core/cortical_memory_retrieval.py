"""Confidence-aware retrieval from sparse cortical associative memory.

The confidence values are heuristic diagnostics, not calibrated probabilities.
Retrieval is rejected when no key is sufficiently similar or when selected
values strongly disagree with one another.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple

import torch
import torch.nn.functional as F


@dataclass(frozen=True)
class CorticalMemoryRetrieval:
    context: torch.Tensor
    slot_indices: torch.Tensor
    slot_ids: Tuple[Tuple[str, ...], ...]
    similarities: torch.Tensor
    weights: torch.Tensor
    confidence: torch.Tensor
    uncertainty: torch.Tensor
    conflict: torch.Tensor
    accepted: torch.Tensor

    def detached(self) -> "CorticalMemoryRetrieval":
        """Return graph-free diagnostics while preserving immutable slot identities."""
        return CorticalMemoryRetrieval(
            context=self.context.detach(),
            slot_indices=self.slot_indices.detach(),
            slot_ids=self.slot_ids,
            similarities=self.similarities.detach(),
            weights=self.weights.detach(),
            confidence=self.confidence.detach(),
            uncertainty=self.uncertainty.detach(),
            conflict=self.conflict.detach(),
            accepted=self.accepted.detach(),
        )


def retrieve_cortical_memory(
    query: torch.Tensor,
    keys: torch.Tensor,
    values: torch.Tensor,
    slot_ids: Tuple[str, ...],
    *,
    top_k: int = 4,
    min_similarity: float = 0.20,
    max_conflict: float = 0.60,
    temperature: float = 0.15,
) -> CorticalMemoryRetrieval:
    """Retrieve only sufficiently relevant, internally consistent associations."""
    if not torch.is_tensor(query) or query.ndim != 2:
        raise ValueError("query must have shape [batch, hidden]")
    if not torch.is_tensor(keys) or not torch.is_tensor(values):
        raise TypeError("keys and values must be tensors")
    if keys.ndim != 3 or values.ndim != 3:
        raise ValueError("keys and values must have shape [batch, slots, hidden]")
    if keys.shape != values.shape:
        raise ValueError("keys and values must have identical shapes")
    batch, slots, hidden = keys.shape
    if tuple(query.shape) != (batch, hidden):
        raise ValueError("query shape must match memory batch and hidden dimensions")
    if len(slot_ids) != slots or len(set(slot_ids)) != len(slot_ids):
        raise ValueError("slot_ids must uniquely identify every memory slot")
    if isinstance(top_k, bool) or not isinstance(top_k, int) or top_k < 1:
        raise ValueError("top_k must be a positive integer")
    if not 0.0 <= min_similarity <= 1.0:
        raise ValueError("min_similarity must be in [0, 1]")
    if not 0.0 <= max_conflict <= 1.0:
        raise ValueError("max_conflict must be in [0, 1]")
    if not torch.isfinite(torch.tensor(float(temperature))) or temperature <= 0:
        raise ValueError("temperature must be finite and positive")
    if keys.device != query.device or values.device != query.device:
        raise ValueError("query and memory tensors must share a device")
    if keys.dtype != query.dtype or values.dtype != query.dtype:
        raise ValueError("query and memory tensors must share a dtype")
    if not torch.isfinite(query).all() or not torch.isfinite(keys).all() or not torch.isfinite(values).all():
        raise ValueError("query and memory tensors must be finite")

    empty_context = torch.zeros_like(query)
    if slots == 0:
        empty_long = torch.empty((batch, 0), dtype=torch.long, device=query.device)
        empty_float = query.new_empty((batch, 0))
        zeros = query.new_zeros((batch, 1))
        ones = query.new_ones((batch, 1))
        return CorticalMemoryRetrieval(
            empty_context, empty_long, tuple(() for _ in range(batch)),
            empty_float, empty_float, zeros, ones, zeros,
            torch.zeros((batch, 1), dtype=torch.bool, device=query.device),
        )

    count = min(int(top_k), slots)
    normalized_query = F.normalize(query, dim=-1, eps=1e-8)
    normalized_keys = F.normalize(keys, dim=-1, eps=1e-8)
    all_similarities = torch.bmm(
        normalized_keys, normalized_query.unsqueeze(-1)
    ).squeeze(-1).clamp(-1.0, 1.0)
    similarities, indices = torch.topk(all_similarities, count, dim=-1)
    eligible = similarities >= float(min_similarity)

    logits = (similarities / float(temperature)).masked_fill(~eligible, float("-inf"))
    has_candidate = eligible.any(dim=-1, keepdim=True)
    logits = torch.where(has_candidate, logits, torch.zeros_like(logits))
    weights = torch.softmax(logits, dim=-1) * eligible.to(query.dtype)
    weights = weights / weights.sum(dim=-1, keepdim=True).clamp_min(1e-8)

    selected_values = torch.gather(
        values, 1, indices.unsqueeze(-1).expand(-1, -1, hidden)
    )
    normalized_values = F.normalize(selected_values, dim=-1, eps=1e-8)
    pair_similarity = torch.bmm(
        normalized_values, normalized_values.transpose(1, 2)
    ).clamp(-1.0, 1.0)
    pair_disagreement = (1.0 - pair_similarity) * 0.5
    pair_weights = weights.unsqueeze(-1) * weights.unsqueeze(-2)
    off_diagonal = 1.0 - torch.eye(count, device=query.device, dtype=query.dtype)
    pair_weights = pair_weights * off_diagonal
    conflict = (
        (pair_weights * pair_disagreement).sum(dim=(1, 2), keepdim=False)
        / pair_weights.sum(dim=(1, 2)).clamp_min(1e-8)
    ).unsqueeze(-1)
    if count == 1:
        conflict = torch.zeros_like(conflict)

    max_similarity = similarities.masked_fill(~eligible, -1.0).max(dim=-1, keepdim=True).values
    confidence = max_similarity.clamp(0.0, 1.0) * (1.0 - conflict)
    accepted = has_candidate & (conflict <= float(max_conflict))
    context = torch.sum(weights.unsqueeze(-1) * selected_values, dim=1)
    context = context * accepted.to(context.dtype)
    confidence = confidence * accepted.to(confidence.dtype)
    uncertainty = 1.0 - confidence

    ids = []
    index_rows = indices.detach().cpu().tolist()
    eligible_rows = eligible.detach().cpu().tolist()
    weight_rows = weights.detach().cpu().tolist()
    for row_indices, row_eligible, row_weights in zip(index_rows, eligible_rows, weight_rows):
        ids.append(tuple(
            slot_ids[index]
            for index, is_eligible, weight in zip(row_indices, row_eligible, row_weights)
            if is_eligible and weight > 0.0
        ))

    return CorticalMemoryRetrieval(
        context=context,
        slot_indices=indices,
        slot_ids=tuple(ids),
        similarities=similarities,
        weights=weights,
        confidence=confidence,
        uncertainty=uncertainty,
        conflict=conflict,
        accepted=accepted,
    )


__all__ = ["CorticalMemoryRetrieval", "retrieve_cortical_memory"]
