"""Sparse spike-to-conductance event projection.

Maps presynaptic spikes over a fixed directed edge list to postsynaptic
excitatory/inhibitory conductance increments. Does not own neuron integration,
synaptic decay, or plasticity state.
"""
from __future__ import annotations

from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class SparseConnectivity:
    """Fixed directed connectivity with conductance-valued edge strengths."""

    pre_indices: torch.Tensor
    post_indices: torch.Tensor
    weights_nS: torch.Tensor
    is_inhibitory: torch.Tensor
    n_pre: int
    n_post: int

    def __post_init__(self) -> None:
        if self.n_pre < 1 or self.n_post < 1:
            raise ValueError("n_pre and n_post must be positive")
        edge_count = self.pre_indices.numel()
        if self.pre_indices.ndim != 1 or self.post_indices.ndim != 1:
            raise ValueError("edge indices must be vectors [edge]")
        if self.post_indices.numel() != edge_count:
            raise ValueError("pre_indices and post_indices must have equal length")
        if self.weights_nS.shape != (edge_count,):
            raise ValueError("weights_nS must have shape [edge]")
        if self.is_inhibitory.shape != (edge_count,):
            raise ValueError("is_inhibitory must have shape [edge]")
        if self.pre_indices.dtype != torch.int64 or self.post_indices.dtype != torch.int64:
            raise TypeError("edge indices must use torch.int64")
        if self.is_inhibitory.dtype != torch.bool:
            raise TypeError("is_inhibitory must use torch.bool")
        tensors = (self.post_indices, self.weights_nS, self.is_inhibitory)
        if any(t.device != self.pre_indices.device for t in tensors):
            raise ValueError("all connectivity tensors must share a device")
        if not self.weights_nS.is_floating_point():
            raise TypeError("weights_nS must use a floating-point dtype")
        if torch.any(self.pre_indices < 0) or torch.any(self.pre_indices >= self.n_pre):
            raise ValueError("pre edge index is outside population")
        if torch.any(self.post_indices < 0) or torch.any(self.post_indices >= self.n_post):
            raise ValueError("post edge index is outside population")
        if not torch.isfinite(self.weights_nS).all():
            raise ValueError("weights_nS must be finite")
        if torch.any(self.weights_nS < 0):
            raise ValueError("weights_nS must be non-negative")

    @property
    def edge_count(self) -> int:
        return int(self.pre_indices.numel())

    @property
    def device(self) -> torch.device:
        return self.pre_indices.device

    @property
    def dtype(self) -> torch.dtype:
        return self.weights_nS.dtype


@dataclass
class ConductanceEvents:
    """Postsynaptic conductance increments for one simulation step."""

    excitatory_nS: torch.Tensor
    inhibitory_nS: torch.Tensor


class SparseEventProjector:
    """Project presynaptic spikes to postsynaptic conductance increments.

    pre_spikes has shape [batch, n_pre]. Returned tensors have shape
    [batch, n_post]. A caller must enqueue these events for the next
    integration step to make propagation delay explicit.
    """

    def __init__(self, connectivity: SparseConnectivity) -> None:
        self.connectivity = connectivity

    def project(
        self,
        pre_spikes: torch.Tensor,
        *,
        weights_nS: torch.Tensor | None = None,
    ) -> ConductanceEvents:
        graph = self.connectivity
        if pre_spikes.ndim != 2 or pre_spikes.shape[1] != graph.n_pre:
            raise ValueError("pre_spikes must have shape [batch, n_pre]")
        if pre_spikes.dtype != torch.bool:
            raise TypeError("pre_spikes must use torch.bool")
        if pre_spikes.device != graph.device:
            raise ValueError("pre_spikes and connectivity must share a device")

        weights = graph.weights_nS if weights_nS is None else weights_nS
        if weights.ndim == 1:
            if weights.shape != (graph.edge_count,):
                raise ValueError("weights_nS must have shape [edge] or [batch, edge]")
            weights = weights.unsqueeze(0).expand(pre_spikes.shape[0], -1)
        elif weights.shape != (pre_spikes.shape[0], graph.edge_count):
            raise ValueError("batched weights_nS must have shape [batch, edge]")
        if weights.device != graph.device or weights.dtype != graph.dtype:
            raise ValueError("weights_nS must match connectivity device and dtype")
        if not torch.isfinite(weights).all() or torch.any(weights < 0):
            raise ValueError("weights_nS must be finite and non-negative")

        exc = torch.zeros(
            (pre_spikes.shape[0], graph.n_post),
            device=graph.device,
            dtype=graph.dtype,
        )
        inh = torch.zeros_like(exc)
        if graph.edge_count == 0:
            return ConductanceEvents(exc, inh)

        active = pre_spikes.index_select(1, graph.pre_indices).to(graph.dtype)
        increments = active * weights
        exc_mask = ~graph.is_inhibitory
        inh_mask = graph.is_inhibitory
        if torch.any(exc_mask):
            exc.index_add_(1, graph.post_indices[exc_mask], increments[:, exc_mask])
        if torch.any(inh_mask):
            inh.index_add_(1, graph.post_indices[inh_mask], increments[:, inh_mask])
        return ConductanceEvents(exc, inh)
