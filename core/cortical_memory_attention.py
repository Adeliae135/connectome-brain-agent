"""Gated retrieval of consolidated cortical associations into active processing.

This module retrieves from the persistent associative matrix and injects a
norm-bounded residual into a query/context representation. The caller decides
which cognitive pathway consumes it.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import torch
import torch.nn as nn

from core.hippocampal_cortical_consolidation import (
    CorticalAssociativeMemoryState,
    HippocampalCorticalConsolidator,
)


@dataclass(frozen=True)
class CorticalAttentionOutput:
    """Attention-enriched representation and diagnostics."""

    fused: torch.Tensor
    recalled: torch.Tensor
    gate: torch.Tensor
    context_scale: torch.Tensor


class CorticalMemoryAttention(nn.Module):
    """Learned, conservative residual gate over cortical associative recall."""

    def __init__(
        self,
        hidden_dim: int,
        *,
        initial_gate: float = 0.05,
        max_context_ratio: float = 1.0,
    ) -> None:
        super().__init__()
        if isinstance(hidden_dim, bool) or not isinstance(hidden_dim, int) or hidden_dim < 1:
            raise ValueError("hidden_dim must be a positive integer")
        if not 0.0 < initial_gate < 1.0:
            raise ValueError("initial_gate must be in (0, 1)")
        if not torch.isfinite(torch.tensor(max_context_ratio)) or max_context_ratio <= 0:
            raise ValueError("max_context_ratio must be finite and positive")
        bottleneck = max(1, hidden_dim // 4)
        self.hidden_dim = hidden_dim
        self.max_context_ratio = float(max_context_ratio)
        self.gate_network = nn.Sequential(
            nn.Linear(hidden_dim * 2, bottleneck),
            nn.GELU(),
            nn.Linear(bottleneck, 1),
        )
        final = self.gate_network[-1]
        nn.init.zeros_(final.weight)
        nn.init.constant_(final.bias, torch.logit(torch.tensor(initial_gate)).item())

    def forward(
        self,
        query: torch.Tensor,
        memory_state: CorticalAssociativeMemoryState,
        *,
        consolidator: Optional[HippocampalCorticalConsolidator] = None,
    ) -> CorticalAttentionOutput:
        if not torch.is_tensor(query) or query.ndim != 2:
            raise ValueError("query must have shape [batch, hidden]")
        if query.shape[1] != self.hidden_dim:
            raise ValueError("query hidden dimension does not match attention module")
        if not torch.is_floating_point(query) or not torch.isfinite(query).all():
            raise ValueError("query must contain finite floating-point values")
        if not isinstance(memory_state, CorticalAssociativeMemoryState):
            raise TypeError("memory_state must be a CorticalAssociativeMemoryState")
        if memory_state.slow_weights.shape[0] != query.shape[0]:
            raise ValueError("query and cortical memory batch sizes must match")
        if memory_state.hidden_dim != self.hidden_dim:
            raise ValueError("cortical memory hidden dimension does not match attention module")
        if memory_state.slow_weights.device != query.device:
            raise ValueError("query and cortical memory must share a device")
        if memory_state.slow_weights.dtype != query.dtype:
            raise ValueError("query and cortical memory must share a dtype")

        engine = consolidator or HippocampalCorticalConsolidator()
        recalled = engine.recall(query, memory_state)
        query_norm = torch.linalg.vector_norm(query, dim=-1, keepdim=True)
        recalled_norm = torch.linalg.vector_norm(recalled, dim=-1, keepdim=True)
        allowed_norm = query_norm * self.max_context_ratio
        context_scale = torch.clamp(
            allowed_norm / recalled_norm.clamp_min(torch.finfo(query.dtype).eps),
            max=1.0,
        )
        bounded_recall = recalled * context_scale
        gate = torch.sigmoid(self.gate_network(torch.cat((query, bounded_recall), dim=-1)))
        fused = query + gate * bounded_recall
        return CorticalAttentionOutput(
            fused=fused,
            recalled=recalled,
            gate=gate,
            context_scale=context_scale,
        )


__all__ = ["CorticalAttentionOutput", "CorticalMemoryAttention"]
