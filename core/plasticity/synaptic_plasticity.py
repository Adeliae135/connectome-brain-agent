"""Pair-based spike-timing-dependent plasticity reference rule."""
from __future__ import annotations
from dataclasses import dataclass
import math
import torch


@dataclass(frozen=True)
class PairSTDPParameters:
    tau_plus_ms: float = 20.0
    tau_minus_ms: float = 20.0
    a_plus: float = 0.01
    a_minus: float = 0.012
    weight_min: float = 0.0
    weight_max: float = 1.0

    def __post_init__(self):
        for name, value in (("tau_plus_ms", self.tau_plus_ms), ("tau_minus_ms", self.tau_minus_ms)):
            if not math.isfinite(value) or value <= 0:
                raise ValueError(f"{name} must be finite and positive")
        for name, value in (("a_plus", self.a_plus), ("a_minus", self.a_minus)):
            if not math.isfinite(value) or value < 0:
                raise ValueError(f"{name} must be finite and non-negative")
        if not math.isfinite(self.weight_min) or not math.isfinite(self.weight_max):
            raise ValueError("weight bounds must be finite")
        if self.weight_min > self.weight_max:
            raise ValueError("weight_min must not exceed weight_max")


@dataclass
class PairSTDPState:
    pre_trace: torch.Tensor
    post_trace: torch.Tensor
    weights: torch.Tensor


@dataclass
class PairSTDPTrace:
    weights: torch.Tensor
    delta_weights: torch.Tensor
    final_state: PairSTDPState


class PairSTDP:
    """Vectorized pair-STDP over a fixed directed edge list.

    Spike tensors are bool [batch, neuron]. State traces are [batch, neuron]
    and weights are [batch, edge]. Simultaneous events use prior traces only.
    """
    def __init__(self, pre_indices: torch.Tensor, post_indices: torch.Tensor,
                 parameters: PairSTDPParameters | None = None):
        if pre_indices.ndim != 1 or post_indices.ndim != 1 or pre_indices.shape != post_indices.shape:
            raise ValueError("edge indices must be equal-shaped vectors [edge]")
        if pre_indices.dtype != torch.int64 or post_indices.dtype != torch.int64:
            raise TypeError("edge indices must use torch.int64")
        if pre_indices.device != post_indices.device:
            raise ValueError("edge indices must share a device")
        if torch.any(pre_indices < 0) or torch.any(post_indices < 0):
            raise ValueError("edge indices must be non-negative")
        self.pre_indices, self.post_indices = pre_indices, post_indices
        self.config = parameters or PairSTDPParameters()

    def initial_state(self, batch_size: int, n_pre: int, n_post: int, *,
                      device: str | torch.device | None = None,
                      dtype: torch.dtype = torch.float32,
                      initial_weights: torch.Tensor | None = None) -> PairSTDPState:
        if min(batch_size, n_pre, n_post) < 1:
            raise ValueError("batch_size, n_pre, and n_post must be positive")
        target = self.pre_indices.device if device is None else torch.device(device)
        if self.pre_indices.device != target:
            raise ValueError("edge indices must be on the requested state device")
        if self.pre_indices.numel() and int(self.pre_indices.max()) >= n_pre:
            raise ValueError("pre edge index is outside n_pre")
        if self.post_indices.numel() and int(self.post_indices.max()) >= n_post:
            raise ValueError("post edge index is outside n_post")
        pre = torch.zeros((batch_size, n_pre), device=target, dtype=dtype)
        post = torch.zeros((batch_size, n_post), device=target, dtype=dtype)
        if initial_weights is None:
            initial = min(max(0.5, self.config.weight_min), self.config.weight_max)
            weights = torch.full((batch_size, self.pre_indices.numel()), initial, device=target, dtype=dtype)
        else:
            if initial_weights.ndim == 1:
                if initial_weights.shape[0] != self.pre_indices.numel():
                    raise ValueError("initial_weights must match edge count")
                initial_weights = initial_weights.unsqueeze(0).expand(batch_size, -1)
            if initial_weights.shape != (batch_size, self.pre_indices.numel()):
                raise ValueError("initial_weights must have shape [batch, edge]")
            if initial_weights.device != target or initial_weights.dtype != dtype:
                raise ValueError("initial_weights must match state device and dtype")
            if not torch.isfinite(initial_weights).all():
                raise ValueError("initial_weights must be finite")
            weights = initial_weights.clamp(self.config.weight_min, self.config.weight_max).clone()
        return PairSTDPState(pre, post, weights)

    def step(self, pre_spikes: torch.Tensor, post_spikes: torch.Tensor,
             state: PairSTDPState, *, dt_ms: float) -> tuple[PairSTDPState, torch.Tensor]:
        if not math.isfinite(dt_ms) or dt_ms <= 0:
            raise ValueError("dt_ms must be finite and positive")
        if pre_spikes.ndim != 2 or post_spikes.ndim != 2:
            raise ValueError("spike tensors must have shape [batch, neuron]")
        batch = pre_spikes.shape[0]
        if post_spikes.shape[0] != batch:
            raise ValueError("pre and post spike batches must match")
        if pre_spikes.dtype != torch.bool or post_spikes.dtype != torch.bool:
            raise TypeError("spike tensors must use torch.bool")
        if pre_spikes.device != post_spikes.device or pre_spikes.device != self.pre_indices.device:
            raise ValueError("spikes and edge indices must share a device")
        if self.pre_indices.numel():
            if int(self.pre_indices.max()) >= pre_spikes.shape[1]:
                raise ValueError("pre edge index is outside pre_spikes")
            if int(self.post_indices.max()) >= post_spikes.shape[1]:
                raise ValueError("post edge index is outside post_spikes")
        if state.pre_trace.shape != pre_spikes.shape or state.post_trace.shape != post_spikes.shape:
            raise ValueError("trace state shapes must match spike populations")
        if state.weights.shape != (batch, self.pre_indices.numel()):
            raise ValueError("weight state shape must be [batch, edge]")
        tensors = (state.pre_trace, state.post_trace, state.weights)
        if any(t.device != pre_spikes.device for t in tensors):
            raise ValueError("state and spikes must share a device")
        if any(not t.is_floating_point() for t in tensors):
            raise TypeError("plasticity state must use floating-point tensors")
        if any(t.dtype != state.pre_trace.dtype for t in tensors):
            raise ValueError("plasticity state tensors must share a dtype")

        p = self.config
        pre_trace = state.pre_trace * math.exp(-dt_ms / p.tau_plus_ms)
        post_trace = state.post_trace * math.exp(-dt_ms / p.tau_minus_ms)
        pre_event, post_event = pre_spikes.to(pre_trace.dtype), post_spikes.to(post_trace.dtype)
        if self.pre_indices.numel():
            potentiation = p.a_plus * pre_trace.index_select(1, self.pre_indices) * post_event.index_select(1, self.post_indices)
            depression = p.a_minus * post_trace.index_select(1, self.post_indices) * pre_event.index_select(1, self.pre_indices)
            delta = potentiation - depression
        else:
            delta = state.weights.new_zeros(state.weights.shape)
        weights = (state.weights + delta).clamp(p.weight_min, p.weight_max)
        next_state = PairSTDPState(pre_trace + pre_event, post_trace + post_event, weights)
        return next_state, weights - state.weights

    def simulate(self, pre_spikes: torch.Tensor, post_spikes: torch.Tensor,
                 state: PairSTDPState, *, dt_ms: float) -> PairSTDPTrace:
        if pre_spikes.ndim != 3 or post_spikes.ndim != 3:
            raise ValueError("spike traces must have shape [time, batch, neuron]")
        if pre_spikes.shape[:2] != post_spikes.shape[:2]:
            raise ValueError("pre and post time/batch dimensions must match")
        if pre_spikes.shape[0] < 1:
            raise ValueError("spike traces must contain at least one timestep")
        weights, deltas = [], []
        for pre_t, post_t in zip(pre_spikes.unbind(0), post_spikes.unbind(0)):
            state, delta = self.step(pre_t, post_t, state, dt_ms=dt_ms)
            weights.append(state.weights)
            deltas.append(delta)
        return PairSTDPTrace(torch.stack(weights), torch.stack(deltas), state)
