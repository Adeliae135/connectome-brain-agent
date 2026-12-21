"""Precision-weighted prediction-error modulation for three-factor plasticity.

Prediction error controls the gain of an explicitly supplied signed teaching
signal. It does not infer whether an error should potentiate or depress a
synapse; that direction remains task- or circuit-defined.
"""
from __future__ import annotations

from dataclasses import dataclass
import math

import torch

from core.eligibility_traces import (
    ThreeFactorSTDP,
    ThreeFactorSTDPResult,
    ThreeFactorSTDPState,
)


@dataclass(frozen=True, slots=True)
class PlasticityModulation:
    prediction_error: float
    precision: float
    task_modulator: float
    gain: float
    effective_modulator: float


class PredictionErrorPlasticityBridge:
    """Scale three-factor STDP using a calibrated prediction-error signal.

    effective_modulator = task_modulator * (1 + error_gain * error * precision)

    The signed task_modulator determines update direction. Prediction error and
    precision only scale its magnitude. A baseline gain of one preserves the
    original three-factor learning behavior when prediction error is zero.
    """

    def __init__(self, rule: ThreeFactorSTDP, *, error_gain: float = 1.0) -> None:
        if not isinstance(rule, ThreeFactorSTDP):
            raise TypeError("rule must be a ThreeFactorSTDP instance")
        if isinstance(error_gain, bool) or not isinstance(error_gain, (int, float)):
            raise TypeError("error_gain must be numeric")
        if not math.isfinite(float(error_gain)) or error_gain < 0:
            raise ValueError("error_gain must be finite and non-negative")
        self.rule = rule
        self.error_gain = float(error_gain)

    @staticmethod
    def _unit(name: str, value: float) -> float:
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise TypeError(f"{name} must be numeric")
        if not math.isfinite(float(value)) or not 0.0 <= value <= 1.0:
            raise ValueError(f"{name} must be finite and in [0, 1]")
        return float(value)

    def effective_modulator(
        self, *, prediction_error: float, precision: float, task_modulator: float
    ) -> PlasticityModulation:
        error = self._unit("prediction_error", prediction_error)
        confidence = self._unit("precision", precision)
        if isinstance(task_modulator, bool) or not isinstance(task_modulator, (int, float)):
            raise TypeError("task_modulator must be numeric")
        if not math.isfinite(float(task_modulator)):
            raise ValueError("task_modulator must be finite")
        gain = 1.0 + self.error_gain * error * confidence
        signed = float(task_modulator)
        return PlasticityModulation(
            prediction_error=error,
            precision=confidence,
            task_modulator=signed,
            gain=gain,
            effective_modulator=signed * gain,
        )

    def step(
        self,
        pre_spikes: torch.Tensor,
        post_spikes: torch.Tensor,
        state: ThreeFactorSTDPState,
        *,
        dt_ms: float,
        prediction_error: float,
        precision: float = 1.0,
        task_modulator: float,
    ) -> tuple[ThreeFactorSTDPResult, PlasticityModulation]:
        modulation = self.effective_modulator(
            prediction_error=prediction_error,
            precision=precision,
            task_modulator=task_modulator,
        )
        result = self.rule.step(
            pre_spikes,
            post_spikes,
            state,
            dt_ms=dt_ms,
            modulator=modulation.effective_modulator,
        )
        return result, modulation


__all__ = ["PlasticityModulation", "PredictionErrorPlasticityBridge"]
