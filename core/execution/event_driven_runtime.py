"""Active-event sparse synaptic projection and deterministic delivery queue."""
from __future__ import annotations
from dataclasses import dataclass
from collections import defaultdict
from typing import DefaultDict
import torch
from core.sparse_connectivity import SparseConnectivity


@dataclass(frozen=True)
class SparseConductanceEvents:
    """Sparse postsynaptic conductance increments for one delivery step."""
    batch_indices: torch.Tensor
    post_indices: torch.Tensor
    weights_nS: torch.Tensor
    is_inhibitory: torch.Tensor
    batch_size: int
    n_post: int

    def __post_init__(self):
        count = self.batch_indices.numel()
        if self.batch_indices.ndim != 1 or self.post_indices.ndim != 1:
            raise ValueError("event indices must be vectors")
        if self.post_indices.numel() != count:
            raise ValueError("batch and post indices must have equal length")
        if self.weights_nS.shape != (count,) or self.is_inhibitory.shape != (count,):
            raise ValueError("event payload tensors must have shape [event]")
        if self.batch_indices.dtype != torch.int64 or self.post_indices.dtype != torch.int64:
            raise TypeError("event indices must use torch.int64")
        if self.is_inhibitory.dtype != torch.bool:
            raise TypeError("is_inhibitory must use torch.bool")
        if self.batch_size < 1 or self.n_post < 1:
            raise ValueError("batch_size and n_post must be positive")
        if any(t.device != self.batch_indices.device for t in
               (self.post_indices, self.weights_nS, self.is_inhibitory)):
            raise ValueError("all event tensors must share a device")
        if not self.weights_nS.is_floating_point():
            raise TypeError("weights_nS must use a floating-point dtype")
        if torch.any(self.batch_indices < 0) or torch.any(self.batch_indices >= self.batch_size):
            raise ValueError("event batch index is outside batch")
        if torch.any(self.post_indices < 0) or torch.any(self.post_indices >= self.n_post):
            raise ValueError("event post index is outside population")
        if not torch.isfinite(self.weights_nS).all() or torch.any(self.weights_nS < 0):
            raise ValueError("event weights must be finite and non-negative")

    @property
    def event_count(self) -> int:
        return int(self.batch_indices.numel())

    @property
    def device(self) -> torch.device:
        return self.batch_indices.device

    @property
    def dtype(self) -> torch.dtype:
        return self.weights_nS.dtype

    def to_dense(self) -> tuple[torch.Tensor, torch.Tensor]:
        """Materialize dense channels only for consumers/reference tests."""
        shape = (self.batch_size, self.n_post)
        exc = torch.zeros(shape, device=self.device, dtype=self.dtype)
        inh = torch.zeros_like(exc)
        if self.event_count:
            mask = ~self.is_inhibitory
            if torch.any(mask):
                exc.index_put_((self.batch_indices[mask], self.post_indices[mask]),
                               self.weights_nS[mask], accumulate=True)
            mask = self.is_inhibitory
            if torch.any(mask):
                inh.index_put_((self.batch_indices[mask], self.post_indices[mask]),
                               self.weights_nS[mask], accumulate=True)
        return exc, inh


class ActiveEventProjector:
    """Route explicit (batch, presynaptic-neuron) events through outgoing edges.

    The outgoing-edge index is built once. Projection visits only supplied
    events and their outgoing edges; it never scans inactive configured edges.
    """
    def __init__(self, connectivity: SparseConnectivity):
        self.connectivity = connectivity
        self._edge_order = torch.argsort(connectivity.pre_indices, stable=True)
        counts = torch.bincount(connectivity.pre_indices, minlength=connectivity.n_pre)
        self._row_ptr = torch.cat((torch.zeros(1, device=connectivity.device,
                                                dtype=torch.int64), counts.cumsum(0)))

    def empty(self, *, batch_size: int) -> SparseConductanceEvents:
        graph = self.connectivity
        indices = torch.empty(0, device=graph.device, dtype=torch.int64)
        return SparseConductanceEvents(
            indices, indices,
            torch.empty(0, device=graph.device, dtype=graph.dtype),
            torch.empty(0, device=graph.device, dtype=torch.bool),
            batch_size, graph.n_post,
        )

    def project(self, event_indices: torch.Tensor, *, batch_size: int,
                weights_nS: torch.Tensor | None = None) -> SparseConductanceEvents:
        graph = self.connectivity
        if batch_size < 1:
            raise ValueError("batch_size must be positive")
        if event_indices.ndim != 2 or event_indices.shape[1] != 2:
            raise ValueError("event_indices must have shape [event, 2]")
        if event_indices.dtype != torch.int64:
            raise TypeError("event_indices must use torch.int64")
        if event_indices.device != graph.device:
            raise ValueError("event_indices and connectivity must share a device")
        if event_indices.numel() == 0:
            return self.empty(batch_size=batch_size)

        batch_ids, pre_ids = event_indices[:, 0], event_indices[:, 1]
        if torch.any(batch_ids < 0) or torch.any(batch_ids >= batch_size):
            raise ValueError("event batch index is outside batch")
        if torch.any(pre_ids < 0) or torch.any(pre_ids >= graph.n_pre):
            raise ValueError("event presynaptic index is outside population")

        counts = self._row_ptr[pre_ids + 1] - self._row_ptr[pre_ids]
        edge_count = int(counts.sum().item())
        if edge_count == 0:
            return self.empty(batch_size=batch_size)
        owner = torch.repeat_interleave(
            torch.arange(pre_ids.numel(), device=graph.device, dtype=torch.int64), counts)
        starts = torch.cumsum(counts, dim=0) - counts
        offsets = torch.arange(edge_count, device=graph.device, dtype=torch.int64) - torch.repeat_interleave(starts, counts)
        sorted_ids = self._row_ptr[pre_ids[owner]] + offsets
        edge_ids = self._edge_order[sorted_ids]

        weights = graph.weights_nS if weights_nS is None else weights_nS
        if weights.device != graph.device or weights.dtype != graph.dtype:
            raise ValueError("weights_nS must match connectivity device and dtype")
        if weights.ndim == 1:
            if weights.shape != (graph.edge_count,):
                raise ValueError("weights_nS must have shape [edge] or [batch, edge]")
            event_weights = weights.index_select(0, edge_ids)
        elif weights.ndim == 2:
            if weights.shape != (batch_size, graph.edge_count):
                raise ValueError("batched weights_nS must have shape [batch, edge]")
            event_weights = weights[batch_ids[owner], edge_ids]
        else:
            raise ValueError("weights_nS must have shape [edge] or [batch, edge]")
        # Validate only weights selected by active presynaptic events.
        # The immutable base connectivity was validated once at construction;
        # scanning a full plasticity tensor here would reintroduce O(E) work
        # even when the active event set touches only a few outgoing edges.
        if not torch.isfinite(event_weights).all() or torch.any(event_weights < 0):
            raise ValueError("active event weights must be finite and non-negative")

        return SparseConductanceEvents(
            batch_ids[owner], graph.post_indices[edge_ids], event_weights,
            graph.is_inhibitory[edge_ids], batch_size, graph.n_post)


class SparseEventQueue:
    """Deterministic integer-step queue for sparse conductance event batches."""
    def __init__(self):
        self._pending: DefaultDict[int, list[SparseConductanceEvents]] = defaultdict(list)
        self._last_popped_step = -1

    def schedule(self, events: SparseConductanceEvents, *, current_step: int,
                 delay_steps: int = 1) -> int:
        if isinstance(current_step, bool) or not isinstance(current_step, int) or current_step < 0:
            raise ValueError("current_step must be a non-negative integer")
        if isinstance(delay_steps, bool) or not isinstance(delay_steps, int) or delay_steps < 1:
            raise ValueError("delay_steps must be a positive integer")
        delivery = current_step + delay_steps
        if delivery <= self._last_popped_step:
            raise ValueError("cannot schedule an event into an already processed step")
        self._pending[delivery].append(events)
        return delivery

    def pop_due(self, *, step: int) -> tuple[SparseConductanceEvents, ...]:
        if isinstance(step, bool) or not isinstance(step, int) or step < 0:
            raise ValueError("step must be a non-negative integer")
        if step <= self._last_popped_step:
            raise ValueError("queue steps must be popped in strictly increasing order")
        overdue = [pending for pending in self._pending if pending < step]
        if overdue:
            raise ValueError(f"undelivered events exist for earlier step {min(overdue)}")
        self._last_popped_step = step
        return tuple(self._pending.pop(step, ()))

    @property
    def pending_event_batches(self) -> int:
        return sum(len(items) for items in self._pending.values())
