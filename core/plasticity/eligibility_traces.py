"""Eligibility traces and reward-modulated three-factor STDP.

This is an explicit local-learning research baseline. The modulatory signal is
provided by the caller; the rule does not infer reward or prediction error.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
import json
import math
from typing import Any, Mapping

import torch


@dataclass(frozen=True)
class ThreeFactorSTDPParameters:
    tau_plus_ms: float = 20.0
    tau_minus_ms: float = 20.0
    tau_eligibility_ms: float = 500.0
    a_plus: float = 0.01
    a_minus: float = 0.012
    learning_rate: float = 1.0
    weight_min: float = 0.0
    weight_max: float = 1.0

    def __post_init__(self) -> None:
        for name in ("tau_plus_ms", "tau_minus_ms", "tau_eligibility_ms"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0:
                raise ValueError(f"{name} must be finite and positive")
        for name in ("a_plus", "a_minus", "learning_rate"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value < 0:
                raise ValueError(f"{name} must be finite and non-negative")
        if not math.isfinite(self.weight_min) or not math.isfinite(self.weight_max):
            raise ValueError("weight bounds must be finite")
        if self.weight_min > self.weight_max:
            raise ValueError("weight_min must not exceed weight_max")


@dataclass
class ThreeFactorSTDPState:
    """Complete local plasticity state; traces and weights are [batch, ...]."""

    pre_trace: torch.Tensor
    post_trace: torch.Tensor
    eligibility: torch.Tensor
    weights: torch.Tensor
    logical_step: int = 0
    config_fingerprint: str = ""

    def to_sections(self) -> dict[str, Any]:
        return {
            "three_factor_stdp": {
                "pre_trace": self.pre_trace,
                "post_trace": self.post_trace,
                "eligibility": self.eligibility,
                "weights": self.weights,
                "logical_step": self.logical_step,
                "config_fingerprint": self.config_fingerprint,
            }
        }

    @classmethod
    def from_sections(
        cls,
        sections: Mapping[str, Any],
        *,
        expected_config_fingerprint: str,
        device: str | torch.device = "cpu",
        dtype: torch.dtype = torch.float32,
    ) -> "ThreeFactorSTDPState":
        try:
            values = sections["three_factor_stdp"]
            logical_step = values["logical_step"]
            fingerprint = values["config_fingerprint"]
            tensors = {
                name: values[name].to(device=device, dtype=dtype).contiguous()
                for name in ("pre_trace", "post_trace", "eligibility", "weights")
            }
        except (KeyError, TypeError, AttributeError) as exc:
            raise ValueError("checkpoint is missing valid three-factor STDP state") from exc
        if isinstance(logical_step, bool) or not isinstance(logical_step, int) or logical_step < 0:
            raise ValueError("logical_step must be a non-negative integer")
        if fingerprint != expected_config_fingerprint:
            raise ValueError("three-factor STDP checkpoint configuration does not match")
        state = cls(**tensors, logical_step=logical_step, config_fingerprint=fingerprint)
        if any(not torch.isfinite(t).all() for t in tensors.values()):
            raise ValueError("checkpoint plasticity tensors must be finite")
        if any(not t.is_floating_point() for t in tensors.values()):
            raise TypeError("checkpoint plasticity tensors must be floating point")
        if len({t.dtype for t in tensors.values()}) != 1 or len({t.device for t in tensors.values()}) != 1:
            raise ValueError("checkpoint plasticity tensors must share dtype and device")
        return state


@dataclass
class ThreeFactorSTDPResult:
    state: ThreeFactorSTDPState
    delta_weights: torch.Tensor
    local_eligibility_delta: torch.Tensor


class ThreeFactorSTDP:
    """Pair-STDP eligibility followed by a caller-supplied third-factor update.

    The local eligibility increment uses only prior pre/post traces and current
    pre/post spikes. A reward/prediction-error modulator changes weights but
    does not directly alter eligibility. The caller defines the modulator's
    semantics and timing; positive values potentiate eligible edges and
    negative values depress them.
    """

    def __init__(
        self,
        pre_indices: torch.Tensor,
        post_indices: torch.Tensor,
        parameters: ThreeFactorSTDPParameters | None = None,
    ) -> None:
        if pre_indices.ndim != 1 or post_indices.ndim != 1 or pre_indices.shape != post_indices.shape:
            raise ValueError("edge indices must be equal-shaped vectors [edge]")
        if pre_indices.dtype != torch.int64 or post_indices.dtype != torch.int64:
            raise TypeError("edge indices must use torch.int64")
        if pre_indices.device != post_indices.device:
            raise ValueError("edge indices must share a device")
        if torch.any(pre_indices < 0) or torch.any(post_indices < 0):
            raise ValueError("edge indices must be non-negative")
        self.pre_indices = pre_indices
        self.post_indices = post_indices
        self.config = parameters or ThreeFactorSTDPParameters()
        payload = {
            "model": "three-factor-pair-stdp-eligibility-v1",
            "parameters": asdict(self.config),
        }
        digest = hashlib.sha256(
            json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")
        )
        for tensor in (pre_indices, post_indices):
            canonical = tensor.detach().to("cpu").contiguous()
            digest.update(str(canonical.dtype).encode("ascii"))
            digest.update(canonical.numpy().tobytes())
        self.config_fingerprint = digest.hexdigest()

    def initial_state(
        self,
        batch_size: int,
        n_pre: int,
        n_post: int,
        *,
        device: str | torch.device | None = None,
        dtype: torch.dtype = torch.float32,
        initial_weights: torch.Tensor | None = None,
    ) -> ThreeFactorSTDPState:
        if any(isinstance(v, bool) or not isinstance(v, int) or v < 1 for v in (batch_size, n_pre, n_post)):
            raise ValueError("batch_size, n_pre, and n_post must be positive integers")
        target = self.pre_indices.device if device is None else torch.device(device)
        if target != self.pre_indices.device:
            raise ValueError("edge indices must be on the requested state device")
        if self.pre_indices.numel() and int(self.pre_indices.max()) >= n_pre:
            raise ValueError("pre edge index is outside n_pre")
        if self.post_indices.numel() and int(self.post_indices.max()) >= n_post:
            raise ValueError("post edge index is outside n_post")
        edge_count = self.pre_indices.numel()
        if initial_weights is None:
            initial = min(max(0.5, self.config.weight_min), self.config.weight_max)
            weights = torch.full((batch_size, edge_count), initial, device=target, dtype=dtype)
        else:
            if initial_weights.ndim == 1 and initial_weights.shape == (edge_count,):
                initial_weights = initial_weights.unsqueeze(0).expand(batch_size, -1)
            if initial_weights.shape != (batch_size, edge_count):
                raise ValueError("initial_weights must have shape [edge] or [batch, edge]")
            if initial_weights.device != target or initial_weights.dtype != dtype:
                raise ValueError("initial_weights must match state device and dtype")
            if not torch.isfinite(initial_weights).all():
                raise ValueError("initial_weights must be finite")
            weights = initial_weights.clamp(self.config.weight_min, self.config.weight_max).clone()
        return ThreeFactorSTDPState(
            pre_trace=torch.zeros((batch_size, n_pre), device=target, dtype=dtype),
            post_trace=torch.zeros((batch_size, n_post), device=target, dtype=dtype),
            eligibility=torch.zeros((batch_size, edge_count), device=target, dtype=dtype),
            weights=weights,
            config_fingerprint=self.config_fingerprint,
        )

    def step(
        self,
        pre_spikes: torch.Tensor,
        post_spikes: torch.Tensor,
        state: ThreeFactorSTDPState,
        *,
        dt_ms: float,
        modulator: float | torch.Tensor = 0.0,
    ) -> ThreeFactorSTDPResult:
        if isinstance(dt_ms, bool) or not isinstance(dt_ms, (int, float)) or not math.isfinite(dt_ms) or dt_ms <= 0:
            raise ValueError("dt_ms must be finite and positive")
        if pre_spikes.ndim != 2 or post_spikes.ndim != 2:
            raise ValueError("spike tensors must have shape [batch, neuron]")
        if pre_spikes.dtype != torch.bool or post_spikes.dtype != torch.bool:
            raise TypeError("spike tensors must use torch.bool")
        if pre_spikes.shape[0] != post_spikes.shape[0]:
            raise ValueError("pre and post spike batches must match")
        if pre_spikes.device != post_spikes.device or pre_spikes.device != self.pre_indices.device:
            raise ValueError("spikes and edge indices must share a device")
        batch = pre_spikes.shape[0]
        if self.pre_indices.numel():
            if int(self.pre_indices.max()) >= pre_spikes.shape[1]:
                raise ValueError("pre edge index is outside pre_spikes")
            if int(self.post_indices.max()) >= post_spikes.shape[1]:
                raise ValueError("post edge index is outside post_spikes")
        expected = (
            (state.pre_trace, pre_spikes.shape),
            (state.post_trace, post_spikes.shape),
            (state.eligibility, (batch, self.pre_indices.numel())),
            (state.weights, (batch, self.pre_indices.numel())),
        )
        if any(t.shape != shape for t, shape in expected):
            raise ValueError("plasticity state tensor shape does not match spikes and topology")
        tensors = [t for t, _ in expected]
        if any(t.device != pre_spikes.device for t in tensors):
            raise ValueError("plasticity state and spikes must share a device")
        if any(not t.is_floating_point() for t in tensors):
            raise TypeError("plasticity state must use floating-point tensors")
        if len({t.dtype for t in tensors}) != 1:
            raise ValueError("plasticity state tensors must share a dtype")
        if any(not torch.isfinite(t).all() for t in tensors):
            raise ValueError("plasticity state tensors must be finite")
        if state.config_fingerprint != self.config_fingerprint:
            raise ValueError("plasticity state configuration does not match this rule")
        if isinstance(state.logical_step, bool) or not isinstance(state.logical_step, int) or state.logical_step < 0:
            raise ValueError("logical_step must be a non-negative integer")

        if torch.is_tensor(modulator):
            if not modulator.is_floating_point():
                raise TypeError("modulator tensor must use a floating-point dtype")
            if modulator.device != pre_spikes.device:
                raise ValueError("modulator and spikes must share a device")
            if modulator.dtype != state.weights.dtype:
                raise ValueError("modulator and plasticity state must share a dtype")
            if modulator.ndim == 0:
                signal = modulator.expand(batch)
            elif modulator.shape == (batch,):
                signal = modulator
            else:
                raise ValueError("modulator must be scalar or have shape [batch]")
        else:
            if isinstance(modulator, bool) or not isinstance(modulator, (int, float)) or not math.isfinite(modulator):
                raise ValueError("modulator must be a finite scalar or tensor")
            signal = state.weights.new_full((batch,), float(modulator))
        if not torch.isfinite(signal).all():
            raise ValueError("modulator must be finite")

        p = self.config
        pre_trace = state.pre_trace * math.exp(-dt_ms / p.tau_plus_ms)
        post_trace = state.post_trace * math.exp(-dt_ms / p.tau_minus_ms)
        pre_event = pre_spikes.to(state.pre_trace.dtype)
        post_event = post_spikes.to(state.post_trace.dtype)
        if self.pre_indices.numel():
            local_delta = (
                p.a_plus
                * pre_trace.index_select(1, self.pre_indices)
                * post_event.index_select(1, self.post_indices)
                - p.a_minus
                * post_trace.index_select(1, self.post_indices)
                * pre_event.index_select(1, self.pre_indices)
            )
        else:
            local_delta = state.eligibility.new_zeros(state.eligibility.shape)
        eligibility = (
            state.eligibility * math.exp(-dt_ms / p.tau_eligibility_ms)
            + local_delta
        )
        delta_weights = (
            p.learning_rate * signal.unsqueeze(1) * eligibility
        )
        weights = (state.weights + delta_weights).clamp(p.weight_min, p.weight_max)
        next_state = ThreeFactorSTDPState(
            pre_trace=pre_trace + pre_event,
            post_trace=post_trace + post_event,
            eligibility=eligibility,
            weights=weights,
            logical_step=state.logical_step + 1,
            config_fingerprint=self.config_fingerprint,
        )
        return ThreeFactorSTDPResult(
            state=next_state,
            delta_weights=weights - state.weights,
            local_eligibility_delta=local_delta,
        )
