"""Lightweight online temporal predictor with caller-owned portable state.

The model predicts each feature from its previous value plus a smoothed
first-difference estimate. It learns locally from prediction residuals and
tracks a per-feature residual scale for uncertainty-aware sparse routing.
This is an engineering baseline, not a claim to reproduce cortical prediction.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
import json
import math
from typing import Any, Mapping

import torch


class OnlinePredictiveModelError(RuntimeError):
    """Raised when online predictor state or temporal ordering is invalid."""


@dataclass(frozen=True)
class OnlinePredictiveConfig:
    velocity_learning_rate: float = 0.25
    uncertainty_decay: float = 0.9
    initial_uncertainty: float = 1.0
    uncertainty_floor: float = 1e-4

    def __post_init__(self) -> None:
        for name in (
            "velocity_learning_rate", "uncertainty_decay",
            "initial_uncertainty", "uncertainty_floor",
        ):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise TypeError(f"{name} must be numeric")
            if not math.isfinite(float(value)):
                raise ValueError(f"{name} must be finite")
        if not 0 < self.velocity_learning_rate <= 1:
            raise ValueError("velocity_learning_rate must be in (0, 1]")
        if not 0 <= self.uncertainty_decay < 1:
            raise ValueError("uncertainty_decay must be in [0, 1)")
        if self.initial_uncertainty <= 0 or self.uncertainty_floor <= 0:
            raise ValueError("uncertainty values must be positive")


@dataclass
class OnlinePredictiveState:
    previous_values: torch.Tensor
    velocity: torch.Tensor
    uncertainty: torch.Tensor
    initialized: torch.Tensor
    logical_step: int
    config_fingerprint: str

    def to_sections(self) -> dict[str, Any]:
        return {
            "online_predictive_model": {
                "previous_values": self.previous_values,
                "velocity": self.velocity,
                "uncertainty": self.uncertainty,
                "initialized": self.initialized,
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
    ) -> "OnlinePredictiveState":
        if not dtype.is_floating_point:
            raise TypeError("predictor state dtype must be floating point")
        try:
            values = sections["online_predictive_model"]
            step = values["logical_step"]
            fingerprint = values["config_fingerprint"]
            if isinstance(step, bool) or not isinstance(step, int) or step < -1:
                raise ValueError("logical_step must be an integer >= -1")
            if fingerprint != expected_config_fingerprint:
                raise ValueError("predictor checkpoint configuration does not match")
            previous = values["previous_values"].to(device=device, dtype=dtype).contiguous()
            velocity = values["velocity"].to(device=device, dtype=dtype).contiguous()
            uncertainty = values["uncertainty"].to(device=device, dtype=dtype).contiguous()
            initialized = values["initialized"].to(device=device, dtype=torch.bool).contiguous()
            if previous.ndim != 2 or velocity.shape != previous.shape or uncertainty.shape != previous.shape:
                raise ValueError("predictor checkpoint tensors must share [batch, feature] shape")
            if initialized.shape != (previous.shape[0],):
                raise ValueError("initialized checkpoint must have shape [batch]")
            if any(not torch.isfinite(t).all() for t in (previous, velocity, uncertainty)):
                raise ValueError("predictor checkpoint values must be finite")
            if torch.any(uncertainty <= 0):
                raise ValueError("predictor uncertainty must be positive")
            return cls(previous, velocity, uncertainty, initialized, step, fingerprint)
        except (KeyError, TypeError, AttributeError) as exc:
            raise ValueError("checkpoint is missing valid online predictor state") from exc


@dataclass(frozen=True)
class OnlinePrediction:
    predicted: torch.Tensor
    uncertainty: torch.Tensor
    warmup_mask: torch.Tensor


class OnlinePredictiveModel:
    """Per-feature first-order predictor updated from each observed sample."""

    def __init__(self, config: OnlinePredictiveConfig | None = None) -> None:
        self.config = config or OnlinePredictiveConfig()
        payload = {
            "model": "online-first-difference-predictor-v1",
            "config": asdict(self.config),
        }
        self.config_fingerprint = hashlib.sha256(
            json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
        ).hexdigest()

    def initial_state(
        self,
        batch_size: int,
        feature_count: int,
        *,
        device: str | torch.device = "cpu",
        dtype: torch.dtype = torch.float32,
    ) -> OnlinePredictiveState:
        if isinstance(batch_size, bool) or not isinstance(batch_size, int) or batch_size < 1:
            raise ValueError("batch_size must be a positive integer")
        if isinstance(feature_count, bool) or not isinstance(feature_count, int) or feature_count < 1:
            raise ValueError("feature_count must be a positive integer")
        if not dtype.is_floating_point:
            raise TypeError("predictor dtype must be floating point")
        shape = (batch_size, feature_count)
        return OnlinePredictiveState(
            previous_values=torch.zeros(shape, device=device, dtype=dtype),
            velocity=torch.zeros(shape, device=device, dtype=dtype),
            uncertainty=torch.full(
                shape, self.config.initial_uncertainty, device=device, dtype=dtype
            ),
            initialized=torch.zeros(batch_size, device=device, dtype=torch.bool),
            logical_step=-1,
            config_fingerprint=self.config_fingerprint,
        )

    def step(
        self,
        actual: torch.Tensor,
        state: OnlinePredictiveState,
        *,
        step_index: int,
    ) -> tuple[OnlinePredictiveState, OnlinePrediction]:
        if not isinstance(actual, torch.Tensor) or actual.ndim != 2 or min(actual.shape) < 1:
            raise ValueError("actual must be a non-empty [batch, feature] tensor")
        if not actual.is_floating_point():
            raise TypeError("actual must use a floating-point dtype")
        if not torch.isfinite(actual).all():
            raise ValueError("actual must be finite")
        if not isinstance(state, OnlinePredictiveState):
            raise TypeError("state must be OnlinePredictiveState")
        if state.config_fingerprint != self.config_fingerprint:
            raise OnlinePredictiveModelError("predictor state configuration does not match")
        if state.previous_values.shape != actual.shape:
            raise OnlinePredictiveModelError("predictor state shape does not match input")
        if any(
            tensor.device != actual.device or tensor.dtype != actual.dtype
            for tensor in (state.previous_values, state.velocity, state.uncertainty)
        ):
            raise OnlinePredictiveModelError("predictor state device/dtype does not match input")
        if state.initialized.shape != (actual.shape[0],) or state.initialized.device != actual.device:
            raise OnlinePredictiveModelError("predictor initialized mask does not match batch")
        if isinstance(step_index, bool) or not isinstance(step_index, int):
            raise TypeError("step_index must be an integer")
        if step_index != state.logical_step + 1:
            raise OnlinePredictiveModelError("step_index must be the next consecutive logical step")

        warmup = ~state.initialized
        predicted = state.previous_values + state.velocity
        predicted = torch.where(warmup[:, None], torch.zeros_like(predicted), predicted)
        uncertainty = state.uncertainty.clamp_min(self.config.uncertainty_floor)
        residual = actual - predicted

        learning_rate = self.config.velocity_learning_rate
        observed_delta = actual - state.previous_values
        next_velocity = (
            state.velocity + learning_rate * (observed_delta - state.velocity)
        )
        next_velocity = torch.where(warmup[:, None], torch.zeros_like(next_velocity), next_velocity)

        decay = self.config.uncertainty_decay
        next_uncertainty = (
            state.uncertainty * decay + residual.abs() * (1.0 - decay)
        ).clamp_min(self.config.uncertainty_floor)

        next_state = OnlinePredictiveState(
            previous_values=actual.detach().clone(),
            velocity=next_velocity.detach().clone(),
            uncertainty=next_uncertainty.detach().clone(),
            initialized=torch.ones_like(state.initialized),
            logical_step=step_index,
            config_fingerprint=self.config_fingerprint,
        )
        return next_state, OnlinePrediction(
            predicted=predicted,
            uncertainty=uncertainty,
            warmup_mask=warmup[:, None].expand_as(actual),
        )
