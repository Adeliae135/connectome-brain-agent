"""Gated retrieval of consolidated cortical associations into active processing."""
from __future__ import annotations

from dataclasses import dataclass
import math

import torch
from torch import nn

from core.memory.cortical_memory_retrieval import (
    CorticalMemoryRetrieval,
    retrieve_cortical_memory,
)
from core.memory.hippocampal_cortical_consolidation import CorticalAssociativeMemoryState


@dataclass(frozen=True)
class CorticalAttentionOutput:
    fused: torch.Tensor
    recalled: torch.Tensor
    gate: torch.Tensor
    context_scale: torch.Tensor
    retrieval: CorticalMemoryRetrieval


class CorticalMemoryAttention(nn.Module):
    """Learned residual attention over expandable hippocampal-cortical memory.

    Retrieval fails closed when no sufficiently similar association exists or
    selected values disagree beyond the configured threshold. Accepted context
    is norm-bounded before residual injection. Empty memory is exact identity.
    """

    def __init__(
        self,
        hidden_dim: int,
        *,
        initial_gate: float = 0.05,
        max_context_ratio: float = 1.0,
        top_k: int | None = 4,
        temperature: float = 0.15,
        min_similarity: float = 0.20,
        max_conflict: float = 0.60,
    ) -> None:
        super().__init__()
        if isinstance(hidden_dim, bool) or not isinstance(hidden_dim, int) or hidden_dim < 1:
            raise ValueError("hidden_dim must be a positive integer")
        if not math.isfinite(float(initial_gate)) or not 0.0 < initial_gate < 1.0:
            raise ValueError("initial_gate must be finite and in (0, 1)")
        if not math.isfinite(float(max_context_ratio)) or max_context_ratio <= 0:
            raise ValueError("max_context_ratio must be finite and positive")
        if top_k is not None and (
            isinstance(top_k, bool) or not isinstance(top_k, int) or top_k < 1
        ):
            raise ValueError("top_k must be a positive integer or None")
        if not math.isfinite(float(temperature)) or temperature <= 0:
            raise ValueError("temperature must be finite and positive")
        if not math.isfinite(float(min_similarity)) or not 0.0 <= min_similarity <= 1.0:
            raise ValueError("min_similarity must be finite and in [0, 1]")
        if not math.isfinite(float(max_conflict)) or not 0.0 <= max_conflict <= 1.0:
            raise ValueError("max_conflict must be finite and in [0, 1]")

        bottleneck = max(1, hidden_dim // 4)
        self.hidden_dim = hidden_dim
        self.max_context_ratio = float(max_context_ratio)
        self.top_k = top_k
        self.temperature = float(temperature)
        self.min_similarity = float(min_similarity)
        self.max_conflict = float(max_conflict)
        self.last_retrieval: CorticalMemoryRetrieval | None = None
        self.gate_network = nn.Sequential(
            nn.Linear(hidden_dim * 2, bottleneck),
            nn.GELU(),
            nn.Linear(bottleneck, 1),
        )
        final = self.gate_network[-1]
        nn.init.zeros_(final.weight)
        nn.init.constant_(final.bias, math.log(initial_gate / (1.0 - initial_gate)))

    def forward(
        self,
        query: torch.Tensor,
        memory_state: CorticalAssociativeMemoryState,
    ) -> CorticalAttentionOutput:
        if not torch.is_tensor(query) or query.ndim != 2:
            raise ValueError("query must have shape [batch, hidden]")
        if query.shape[1] != self.hidden_dim:
            raise ValueError("query hidden dimension does not match attention module")
        if not query.is_floating_point() or not torch.isfinite(query).all().item():
            raise ValueError("query must contain finite floating-point values")
        if not isinstance(memory_state, CorticalAssociativeMemoryState):
            raise TypeError("memory_state must be a CorticalAssociativeMemoryState")
        if memory_state.batch_size != query.shape[0]:
            raise ValueError("query and cortical memory batch sizes must match")
        if memory_state.hidden_dim != self.hidden_dim:
            raise ValueError("cortical memory hidden dimension does not match attention module")
        if memory_state.keys.device != query.device or memory_state.keys.dtype != query.dtype:
            raise ValueError("query and cortical memory must share device and dtype")

        retrieval = retrieve_cortical_memory(
            query,
            memory_state,
            top_k=self.top_k if self.top_k is not None else max(1, memory_state.slot_count),
            min_similarity=self.min_similarity,
            max_conflict=self.max_conflict,
            temperature=self.temperature,
        )
        # Retain diagnostics only; never retain the autograd graph in module state.
        self.last_retrieval = retrieval.detached()
        recalled = retrieval.context

        if memory_state.slot_count == 0:
            zeros = torch.zeros_like(query)
            gate = torch.sigmoid(self.gate_network(torch.cat((query, zeros), dim=-1)))
            ones = query.new_ones((query.shape[0], 1))
            return CorticalAttentionOutput(query, zeros, gate, ones, retrieval)

        query_norm = torch.linalg.vector_norm(query, dim=-1, keepdim=True)
        recalled_norm = torch.linalg.vector_norm(recalled, dim=-1, keepdim=True)
        allowed_norm = query_norm * self.max_context_ratio
        context_scale = torch.clamp(
            allowed_norm / recalled_norm.clamp_min(torch.finfo(query.dtype).eps),
            max=1.0,
        )
        bounded_recall = recalled * context_scale
        gate = torch.sigmoid(
            self.gate_network(torch.cat((query, bounded_recall), dim=-1))
        )
        fused = query + gate * bounded_recall
        return CorticalAttentionOutput(fused, recalled, gate, context_scale, retrieval)


__all__ = ["CorticalAttentionOutput", "CorticalMemoryAttention"]
