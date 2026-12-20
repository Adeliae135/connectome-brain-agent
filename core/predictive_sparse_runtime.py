"""Prediction-error-driven sparse allocation for expensive neural processing.

This controller computes inexpensive per-feature residual scores for a dense
prediction/input pair, then emits only selected feature events to downstream
high-cost processors. It does not itself learn a predictor or make the residual
calculation free; savings depend on keeping the prediction/scoring path cheaper
than the processing it gates.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
import json
import math
from typing import Any, Mapping

import torch


class PredictiveSparseRuntimeError(RuntimeError):
    """Raised when predictive sparse execution violates its state contract."""


@dataclass(frozen=True)
class PredictiveSparseConfig:
    """Threshold and resource policy for prediction-error routing."""

    threshold: float = 1.0
    hysteresis_ratio: float = 0.8
    ema_decay: float = 0.0
    uncertainty_floor: float = 1e-6
    max_active_features_per_batch: int | None = None

    def __post_init__(self) -> None:
        for name in ("threshold", "hysteresis_ratio", "ema_decay", "uncertainty_floor"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise TypeError(f"{name} must be numeric")
            if not math.isfinite(float(value)):
                raise ValueError(f"{name} must be finite")
        if self.threshold < 0:
            raise ValueError("threshold must be non-negative")
        if not 0 < self.hysteresis_ratio <= 1:
            raise ValueError("hysteresis_ratio must be in (0, 1]")
        if not 0 <= self.ema_decay < 1:
            raise ValueError("ema_decay must be in [0, 1)")
        if self.uncertainty_floor <= 0:
            raise ValueError("uncertainty_floor must be positive")
        budget = self.max_active_features_per_batch
        if budget is not None and (
            isinstance(budget, bool) or not isinstance(budget, int) or budget < 1
        ):
            raise ValueError("max_active_features_per_batch must be a positive integer or None")


@dataclass
class PredictiveSparseState:
    """Caller-owned temporal state for hysteresis and residual smoothing."""

    score_ema: torch.Tensor
    previous_active: torch.Tensor
    logical_step: int
    config_fingerprint: str

    def to_sections(self) -> dict[str, Any]:
        return {
            "predictive_sparse_runtime": {
                "score_ema": self.score_ema,
                "previous_active": self.previous_active,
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
    ) -> "PredictiveSparseState":
        if not dtype.is_floating_point:
            raise TypeError("checkpoint score dtype must be floating point")
        try:
            values = sections["predictive_sparse_runtime"]
            logical_step = values["logical_step"]
            fingerprint = values["config_fingerprint"]
            if isinstance(logical_step, bool) or not isinstance(logical_step, int) or logical_step < -1:
                raise ValueError("logical_step must be an integer >= -1")
            if fingerprint != expected_config_fingerprint:
                raise ValueError("predictive sparse checkpoint configuration does not match")
            score_ema = values["score_ema"].to(device=device, dtype=dtype).contiguous()
            previous_active = values["previous_active"].to(device=device, dtype=torch.bool).contiguous()
            if score_ema.shape != previous_active.shape or score_ema.ndim != 2:
                raise ValueError("checkpoint tensors must share [batch, feature] shape")
            if not torch.isfinite(score_ema).all() or torch.any(score_ema < 0):
                raise ValueError("checkpoint scores must be finite and non-negative")
            return cls(score_ema, previous_active, logical_step, fingerprint)
        except (KeyError, TypeError, AttributeError) as exc:
            raise ValueError("checkpoint is missing valid predictive sparse state") from exc


@dataclass(frozen=True)
class PredictiveSparseResult:
    """Dense diagnostics plus sparse payload for downstream high-cost execution."""

    active_indices: torch.Tensor
    active_prediction_error: torch.Tensor
    active_scores: torch.Tensor
    active_mask: torch.Tensor
    prediction_error: torch.Tensor
    scores: torch.Tensor
    logical_step: int

    @property
    def active_count(self) -> int:
        return int(self.active_indices.shape[0])

    @property
    def total_features(self) -> int:
        return int(self.active_mask.numel())

    @property
    def active_fraction(self) -> float:
        return self.active_count / self.total_features


class PredictiveSparseRuntime:
    """Route surprising features to expensive downstream computation.

    Inputs are dense [batch, feature] tensors. The inexpensive front-end still
    evaluates residuals for every supplied feature. The intended optimization
    is to avoid running a more expensive neural/circuit processor for features
    whose normalized prediction error remains below threshold.
    """

    def __init__(self, config: PredictiveSparseConfig | None = None) -> None:
        self.config = config or PredictiveSparseConfig()
        payload = {
            "model": "predictive-sparse-runtime-v1",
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
    ) -> PredictiveSparseState:
        if isinstance(batch_size, bool) or not isinstance(batch_size, int) or batch_size < 1:
            raise ValueError("batch_size must be a positive integer")
        if isinstance(feature_count, bool) or not isinstance(feature_count, int) or feature_count < 1:
            raise ValueError("feature_count must be a positive integer")
        if not dtype.is_floating_point:
            raise TypeError("state dtype must be floating point")
        shape = (batch_size, feature_count)
        return PredictiveSparseState(
            score_ema=torch.zeros(shape, device=device, dtype=dtype),
            previous_active=torch.zeros(shape, device=device, dtype=torch.bool),
            logical_step=-1,
            config_fingerprint=self.config_fingerprint,
        )

    def _validate_state(self, state: PredictiveSparseState, actual: torch.Tensor) -> None:
        if not isinstance(state, PredictiveSparseState):
            raise TypeError("state must be a PredictiveSparseState")
        if state.config_fingerprint != self.config_fingerprint:
            raise PredictiveSparseRuntimeError("state configuration does not match runtime")
        if state.score_ema.shape != actual.shape or state.previous_active.shape != actual.shape:
            raise PredictiveSparseRuntimeError("state shape must match [batch, feature] input")
        if state.score_ema.device != actual.device or state.previous_active.device != actual.device:
            raise PredictiveSparseRuntimeError("state and inputs must share a device")
        if state.score_ema.dtype != actual.dtype or state.previous_active.dtype != torch.bool:
            raise PredictiveSparseRuntimeError("state dtype does not match input")
        if not state.score_ema.is_contiguous() or not state.previous_active.is_contiguous():
            raise PredictiveSparseRuntimeError("state tensors must be contiguous")
        if not torch.isfinite(state.score_ema).all() or torch.any(state.score_ema < 0):
            raise PredictiveSparseRuntimeError("state scores must be finite and non-negative")
        if isinstance(state.logical_step, bool) or not isinstance(state.logical_step, int) or state.logical_step < -1:
            raise PredictiveSparseRuntimeError("state logical_step must be an integer >= -1")

    def step(
        self,
        actual: torch.Tensor,
        predicted: torch.Tensor,
        state: PredictiveSparseState,
        *,
        step_index: int,
        uncertainty: torch.Tensor | None = None,
        salience: torch.Tensor | None = None,
        mandatory_mask: torch.Tensor | None = None,
    ) -> tuple[PredictiveSparseState, PredictiveSparseResult]:
        """Score a prediction and select active features for one logical step."""
        if not isinstance(actual, torch.Tensor) or actual.ndim != 2 or min(actual.shape) < 1:
            raise ValueError("actual must be a non-empty [batch, feature] tensor")
        if not isinstance(predicted, torch.Tensor):
            raise TypeError("predicted must be a torch.Tensor")
        if predicted.shape != actual.shape or predicted.device != actual.device or predicted.dtype != actual.dtype:
            raise ValueError("predicted must match actual shape, device, and dtype")
        if not actual.is_floating_point():
            raise TypeError("actual and predicted must use floating-point dtype")
        if not torch.isfinite(actual).all() or not torch.isfinite(predicted).all():
            raise ValueError("actual and predicted must be finite")
        if isinstance(step_index, bool) or not isinstance(step_index, int):
            raise TypeError("step_index must be an integer")
        self._validate_state(state, actual)
        if step_index != state.logical_step + 1:
            raise PredictiveSparseRuntimeError("step_index must be the next consecutive logical step")

        if uncertainty is None:
            scale = torch.ones_like(actual)
        else:
            if uncertainty.shape != actual.shape or uncertainty.device != actual.device or uncertainty.dtype != actual.dtype:
                raise ValueError("uncertainty must match actual shape, device, and dtype")
            if not torch.isfinite(uncertainty).all() or torch.any(uncertainty < 0):
                raise ValueError("uncertainty must be finite and non-negative")
            scale = uncertainty.clamp_min(self.config.uncertainty_floor)

        if salience is None:
            gain = torch.ones_like(actual)
        else:
            if salience.shape != actual.shape or salience.device != actual.device or salience.dtype != actual.dtype:
                raise ValueError("salience must match actual shape, device, and dtype")
            if not torch.isfinite(salience).all() or torch.any(salience < 0):
                raise ValueError("salience must be finite and non-negative")
            gain = salience

        if mandatory_mask is None:
            mandatory = torch.zeros_like(actual, dtype=torch.bool)
        else:
            if mandatory_mask.shape != actual.shape or mandatory_mask.device != actual.device:
                raise ValueError("mandatory_mask must match actual shape and device")
            if mandatory_mask.dtype != torch.bool:
                raise TypeError("mandatory_mask must use torch.bool")
            mandatory = mandatory_mask

        error = actual - predicted
        raw_scores = error.abs() / scale * gain
        decay = self.config.ema_decay
        scores = state.score_ema * decay + raw_scores * (1.0 - decay)
        if not torch.isfinite(scores).all():
            raise PredictiveSparseRuntimeError("prediction scores overflowed or became non-finite")
        threshold = torch.where(
            state.previous_active,
            scores.new_full((), self.config.threshold * self.config.hysteresis_ratio),
            scores.new_full((), self.config.threshold),
        )
        candidates = (scores >= threshold) | mandatory

        budget = self.config.max_active_features_per_batch
        if budget is not None:
            active = torch.zeros_like(candidates)
            for batch_index in range(actual.shape[0]):
                required = torch.nonzero(mandatory[batch_index], as_tuple=False).flatten()
                if required.numel() > budget:
                    raise PredictiveSparseRuntimeError(
                        "mandatory feature count exceeds max_active_features_per_batch"
                    )
                active[batch_index, required] = True
                remaining = budget - int(required.numel())
                eligible = candidates[batch_index] & ~mandatory[batch_index]
                eligible_indices = torch.nonzero(eligible, as_tuple=False).flatten()
                if remaining > 0 and eligible_indices.numel():
                    order = torch.argsort(
                        scores[batch_index, eligible_indices], descending=True, stable=True
                    )
                    chosen = eligible_indices[order[:remaining]]
                    active[batch_index, chosen] = True
        else:
            active = candidates

        indices = torch.nonzero(active, as_tuple=False)
        if indices.numel():
            active_error = error[indices[:, 0], indices[:, 1]]
            active_scores = scores[indices[:, 0], indices[:, 1]]
        else:
            active_error = actual.new_empty((0,))
            active_scores = actual.new_empty((0,))

        next_state = PredictiveSparseState(
            score_ema=scores.detach().clone(),
            previous_active=active.detach().clone(),
            logical_step=step_index,
            config_fingerprint=self.config_fingerprint,
        )
        result = PredictiveSparseResult(
            active_indices=indices,
            active_prediction_error=active_error,
            active_scores=active_scores,
            active_mask=active,
            prediction_error=error,
            scores=scores,
            logical_step=step_index,
        )
        return next_state, result
