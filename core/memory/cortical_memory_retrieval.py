"""Confidence-aware, fail-closed retrieval from expandable cortical memory.

Confidence and conflict are representation-space diagnostics, not calibrated
probabilities or semantic truth judgments. Memory slots use the canonical
[slots, batch, hidden] layout owned by CorticalAssociativeMemoryState.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Tuple

import torch
import torch.nn.functional as F

from core.memory.hippocampal_cortical_consolidation import CorticalAssociativeMemoryState


@dataclass(frozen=True)
class CorticalMemoryRetrieval:
    """Per-query retrieval values and detached-friendly diagnostics."""

    context: torch.Tensor
    slot_indices: torch.Tensor
    trace_ids: Tuple[Tuple[str, ...], ...]
    similarities: torch.Tensor
    weights: torch.Tensor
    confidence: torch.Tensor
    uncertainty: torch.Tensor
    conflict: torch.Tensor
    accepted: torch.Tensor

    def detached(self) -> "CorticalMemoryRetrieval":
        """Return diagnostics without retaining an autograd graph."""
        return CorticalMemoryRetrieval(
            context=self.context.detach(),
            slot_indices=self.slot_indices.detach(),
            trace_ids=self.trace_ids,
            similarities=self.similarities.detach(),
            weights=self.weights.detach(),
            confidence=self.confidence.detach(),
            uncertainty=self.uncertainty.detach(),
            conflict=self.conflict.detach(),
            accepted=self.accepted.detach(),
        )


def retrieve_cortical_memory(
    query: torch.Tensor,
    memory_state: CorticalAssociativeMemoryState,
    *,
    top_k: int = 4,
    min_similarity: float = 0.20,
    max_conflict: float = 0.60,
    temperature: float = 0.15,
) -> CorticalMemoryRetrieval:
    """Retrieve relevant, mutually consistent values or return zero context.

    Similarity is cosine similarity between the query and stored keys.
    Conflict is the retrieval-weighted pairwise disagreement between normalized
    selected values. If no key reaches min_similarity, or conflict exceeds
    max_conflict, the returned context is exactly zero.
    """
    if not torch.is_tensor(query) or query.ndim != 2:
        raise ValueError("query must have shape [batch, hidden]")
    if not isinstance(memory_state, CorticalAssociativeMemoryState):
        raise TypeError("memory_state must be a CorticalAssociativeMemoryState")
    if not query.is_floating_point():
        raise TypeError("query must use a floating-point dtype")
    if tuple(query.shape) != (memory_state.batch_size, memory_state.hidden_dim):
        raise ValueError("query shape does not match cortical associative memory")
    if query.device != memory_state.keys.device or query.dtype != memory_state.keys.dtype:
        raise ValueError("query and memory must share device and dtype")
    if not torch.isfinite(query).all().item():
        raise ValueError("query must contain only finite values")
    if isinstance(top_k, bool) or not isinstance(top_k, int) or top_k < 1:
        raise ValueError("top_k must be a positive integer")
    if not math.isfinite(float(min_similarity)) or not 0.0 <= min_similarity <= 1.0:
        raise ValueError("min_similarity must be finite and in [0, 1]")
    if not math.isfinite(float(max_conflict)) or not 0.0 <= max_conflict <= 1.0:
        raise ValueError("max_conflict must be finite and in [0, 1]")
    if not math.isfinite(float(temperature)) or temperature <= 0.0:
        raise ValueError("temperature must be finite and positive")

    batch, hidden = query.shape
    slots = memory_state.slot_count
    if slots == 0:
        empty_indices = torch.empty((batch, 0), dtype=torch.long, device=query.device)
        empty_values = query.new_empty((batch, 0))
        zeros = query.new_zeros((batch, 1))
        ones = query.new_ones((batch, 1))
        return CorticalMemoryRetrieval(
            context=torch.zeros_like(query),
            slot_indices=empty_indices,
            trace_ids=tuple(() for _ in range(batch)),
            similarities=empty_values,
            weights=empty_values,
            confidence=zeros,
            uncertainty=ones,
            conflict=zeros,
            accepted=torch.zeros((batch, 1), dtype=torch.bool, device=query.device),
        )

    count = min(top_k, slots)
    # Canonical store: [slots, batch, hidden]. Retrieval works per batch row.
    keys = memory_state.keys.permute(1, 0, 2)
    values = memory_state.values.permute(1, 0, 2)
    normalized_query = F.normalize(query, dim=-1, eps=1e-8)
    normalized_keys = F.normalize(keys, dim=-1, eps=1e-8)
    all_similarities = torch.sum(normalized_keys * normalized_query.unsqueeze(1), dim=-1)
    all_similarities = all_similarities.clamp(-1.0, 1.0)
    similarities, indices = torch.topk(all_similarities, count, dim=-1)
    eligible = similarities >= float(min_similarity)

    logits = (similarities / float(temperature)).masked_fill(~eligible, float("-inf"))
    has_candidate = eligible.any(dim=-1, keepdim=True)
    safe_logits = torch.where(has_candidate, logits, torch.zeros_like(logits))
    weights = torch.softmax(safe_logits, dim=-1) * eligible.to(query.dtype)
    weights = weights / weights.sum(dim=-1, keepdim=True).clamp_min(
        torch.finfo(query.dtype).eps
    )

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
    pair_weight_sum = pair_weights.sum(dim=(1, 2), keepdim=False)
    conflict = (
        (pair_weights * pair_disagreement).sum(dim=(1, 2))
        / pair_weight_sum.clamp_min(torch.finfo(query.dtype).eps)
    ).unsqueeze(-1)
    if count == 1:
        conflict = torch.zeros_like(conflict)

    max_similarity = similarities.masked_fill(~eligible, -1.0).max(
        dim=-1, keepdim=True
    ).values.clamp(0.0, 1.0)
    accepted = has_candidate & (conflict <= float(max_conflict))
    confidence = max_similarity * (1.0 - conflict)
    confidence = confidence * accepted.to(query.dtype)
    uncertainty = 1.0 - confidence

    context = torch.sum(weights.unsqueeze(-1) * selected_values, dim=1)
    context = context * accepted.to(query.dtype)

    index_rows = indices.detach().cpu().tolist()
    eligible_rows = eligible.detach().cpu().tolist()
    weight_rows = weights.detach().cpu().tolist()
    trace_ids = tuple(
        tuple(
            memory_state.trace_ids[index]
            for index, is_eligible, weight in zip(row_indices, row_eligible, row_weights)
            if is_eligible and weight > 0.0
        )
        for row_indices, row_eligible, row_weights
        in zip(index_rows, eligible_rows, weight_rows)
    )
    return CorticalMemoryRetrieval(
        context=context,
        slot_indices=indices,
        trace_ids=trace_ids,
        similarities=similarities,
        weights=weights,
        confidence=confidence,
        uncertainty=uncertainty,
        conflict=conflict,
        accepted=accepted,
    )


__all__ = ["CorticalMemoryRetrieval", "retrieve_cortical_memory"]
