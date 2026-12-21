"""Framework-neutral local synaptic plasticity orchestration.

The engine composes a three-factor eligibility rule with a local Hebbian
co-activity trace. Updates are explicit state transitions over sparse edges;
no autograd graph, loss.backward(), or optimizer is involved.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, replace
import hashlib
import json
import math
from typing import Any, Mapping

import torch

from core.eligibility_traces import (
    ThreeFactorSTDP,
    ThreeFactorSTDPResult,
    ThreeFactorSTDPState,
)


@dataclass(frozen=True)
class LocalPlasticityParameters:
    """Parameters for the additional Hebbian co-activity component."""

    hebbian_learning_rate: float = 0.0
    hebbian_tau_ms: float = 100.0

    def __post_init__(self) -> None:
        if (
            isinstance(self.hebbian_learning_rate, bool)
            or not isinstance(self.hebbian_learning_rate, (int, float))
            or not math.isfinite(float(self.hebbian_learning_rate))
            or self.hebbian_learning_rate < 0
        ):
            raise ValueError("hebbian_learning_rate must be finite and non-negative")
        if (
            isinstance(self.hebbian_tau_ms, bool)
            or not isinstance(self.hebbian_tau_ms, (int, float))
            or not math.isfinite(float(self.hebbian_tau_ms))
            or self.hebbian_tau_ms <= 0
        ):
            raise ValueError("hebbian_tau_ms must be finite and positive")


@dataclass
class LocalPlasticityState:
    """Persistent state for one local-plasticity population."""

    three_factor: ThreeFactorSTDPState
    hebbian_trace: torch.Tensor
    engine_fingerprint: str

    def to_sections(self) -> dict[str, Any]:
        sections = self.three_factor.to_sections()
        sections["local_plasticity"] = {
            "hebbian_trace": self.hebbian_trace,
            "engine_fingerprint": self.engine_fingerprint,
        }
        return sections

    @classmethod
    def from_sections(
        cls,
        sections: Mapping[str, Any],
        *,
        expected_config_fingerprint: str,
        expected_engine_fingerprint: str,
        device: str | torch.device = "cpu",
        dtype: torch.dtype = torch.float32,
    ) -> "LocalPlasticityState":
        base = ThreeFactorSTDPState.from_sections(
            sections,
            expected_config_fingerprint=expected_config_fingerprint,
            device=device,
            dtype=dtype,
        )
        try:
            local_section = sections["local_plasticity"]
            if local_section["engine_fingerprint"] != expected_engine_fingerprint:
                raise ValueError("local plasticity checkpoint configuration does not match")
            trace = local_section["hebbian_trace"].to(
                device=device, dtype=dtype
            ).contiguous()
        except (KeyError, TypeError, AttributeError) as exc:
            raise ValueError("checkpoint is missing valid local plasticity state") from exc
        if trace.shape != base.weights.shape:
            raise ValueError("Hebbian trace shape must match synaptic weights")
        if not torch.isfinite(trace).all():
            raise ValueError("Hebbian trace must contain only finite values")
        if not trace.is_floating_point():
            raise TypeError("Hebbian trace must use a floating-point dtype")
        return cls(
            three_factor=base,
            hebbian_trace=trace,
            engine_fingerprint=expected_engine_fingerprint,
        )


@dataclass(frozen=True)
class LocalPlasticityStep:
    state: LocalPlasticityState
    delta_weights: torch.Tensor
    three_factor_result: ThreeFactorSTDPResult
    hebbian_delta: torch.Tensor


class LocalPlasticityEngine:
    """Apply local STDP/three-factor and optional Hebbian updates on sparse edges.

    The signed third-factor signal controls the direction of the three-factor
    update. The Hebbian component is an independent non-negative co-activity
    increment. It can be disabled by setting hebbian_learning_rate to zero.
    """

    def __init__(
        self,
        rule: ThreeFactorSTDP,
        parameters: LocalPlasticityParameters | None = None,
    ) -> None:
        if not isinstance(rule, ThreeFactorSTDP):
            raise TypeError("rule must be a ThreeFactorSTDP instance")
        self.rule = rule
        self.parameters = parameters or LocalPlasticityParameters()

    @property
    def config_fingerprint(self) -> str:
        payload = {
            "model": "local-plasticity-engine-v1",
            "rule": self.rule.config_fingerprint,
            "local_parameters": asdict(self.parameters),
        }
        encoded = json.dumps(
            payload, sort_keys=True, separators=(",", ":"), allow_nan=False
        )
        return hashlib.sha256(encoded.encode("utf-8")).hexdigest()

    def initial_state(
        self,
        batch_size: int,
        n_pre: int,
        n_post: int,
        *,
        device: str | torch.device | None = None,
        dtype: torch.dtype = torch.float32,
        initial_weights: torch.Tensor | None = None,
    ) -> LocalPlasticityState:
        base = self.rule.initial_state(
            batch_size,
            n_pre,
            n_post,
            device=device,
            dtype=dtype,
            initial_weights=initial_weights,
        )
        return LocalPlasticityState(
            three_factor=base,
            hebbian_trace=torch.zeros_like(base.weights),
            engine_fingerprint=self.config_fingerprint,
        )

    def step(
        self,
        pre_spikes: torch.Tensor,
        post_spikes: torch.Tensor,
        state: LocalPlasticityState,
        *,
        dt_ms: float,
        modulator: float | torch.Tensor = 0.0,
    ) -> LocalPlasticityStep:
        if not isinstance(state, LocalPlasticityState):
            raise TypeError("state must be a LocalPlasticityState")
        base = state.three_factor
        if state.engine_fingerprint != self.config_fingerprint:
            raise ValueError("local plasticity state configuration does not match this engine")
        if state.hebbian_trace.shape != base.weights.shape:
            raise ValueError("Hebbian trace shape must match synaptic weights")
        if (
            state.hebbian_trace.device != base.weights.device
            or state.hebbian_trace.dtype != base.weights.dtype
        ):
            raise ValueError("Hebbian trace must match weight device and dtype")
        if not torch.isfinite(state.hebbian_trace).all():
            raise ValueError("Hebbian trace must be finite")
        if any(
            tensor.requires_grad
            for tensor in (
                base.pre_trace,
                base.post_trace,
                base.eligibility,
                base.weights,
                state.hebbian_trace,
            )
        ):
            raise ValueError("local plasticity state must not require gradients")

        if torch.is_tensor(modulator) and modulator.requires_grad:
            raise ValueError("local plasticity modulator must not require gradients")

        result = self.rule.step(
            pre_spikes,
            post_spikes,
            base,
            dt_ms=dt_ms,
            modulator=modulator,
        )
        p = self.parameters
        decay = math.exp(float(-dt_ms) / p.hebbian_tau_ms)
        if self.rule.pre_indices.numel():
            pre = pre_spikes.to(dtype=base.weights.dtype).index_select(
                1, self.rule.pre_indices
            )
            post = post_spikes.to(dtype=base.weights.dtype).index_select(
                1, self.rule.post_indices
            )
            coactivity = pre * post
        else:
            coactivity = torch.zeros_like(base.weights)
        hebbian_trace = state.hebbian_trace * decay + coactivity
        hebbian_delta = p.hebbian_learning_rate * hebbian_trace
        config = self.rule.config
        weights = (result.state.weights + hebbian_delta).clamp(
            config.weight_min, config.weight_max
        )
        next_base = replace(result.state, weights=weights)
        next_state = LocalPlasticityState(
            three_factor=next_base,
            hebbian_trace=hebbian_trace,
            engine_fingerprint=self.config_fingerprint,
        )
        total_delta = weights - base.weights
        if not torch.isfinite(total_delta).all():
            raise FloatingPointError("local plasticity produced a non-finite weight update")
        return LocalPlasticityStep(
            state=next_state,
            delta_weights=total_delta,
            three_factor_result=result,
            hebbian_delta=hebbian_delta,
        )


__all__ = [
    "LocalPlasticityParameters",
    "LocalPlasticityState",
    "LocalPlasticityStep",
    "LocalPlasticityEngine",
]
