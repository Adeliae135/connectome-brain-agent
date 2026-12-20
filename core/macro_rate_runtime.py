"""Macro-scale Wilson-Cowan rate population runtime.

This is an explicitly coarse-grained population model, not a reconstruction of
individual neurons or an empirically fitted cortical circuit. Population rates
are the state variables; individual spikes, membrane voltages, and STDP traces
are intentionally not represented at this resolution.
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import math

import torch

from core.adaptive_multiscale_runtime import (
    TierExecutionContext,
    TierExecutionResult,
)
from core.adaptive_resolution import ResolutionTier


@dataclass(frozen=True)
class MacroRateParameters:
    tau_rate_ms: float = 10.0
    tau_adaptation_ms: float = 200.0
    gain_per_pA: float = 0.02
    threshold_pA: float = 0.0
    adaptation_gain_pA: float = 0.0
    maximum_rate_hz: float = 100.0

    def __post_init__(self) -> None:
        for name in ("tau_rate_ms", "tau_adaptation_ms", "maximum_rate_hz"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise TypeError(f"{name} must be numeric")
            if not math.isfinite(float(value)) or value <= 0:
                raise ValueError(f"{name} must be finite and positive")
        for name in ("gain_per_pA", "threshold_pA", "adaptation_gain_pA"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise TypeError(f"{name} must be numeric")
            if not math.isfinite(float(value)):
                raise ValueError(f"{name} must be finite")


@dataclass
class MacroRateState:
    """Resumable population activity and adaptation state."""

    activity_hz: torch.Tensor
    adaptation: torch.Tensor
    logical_step: int
    config_fingerprint: str


@dataclass(frozen=True)
class MacroRateRequest:
    """Input currents and network definition for a macro-rate simulation.

    input_current_pA: [time, batch, target_population]
    weights: [target_population, source_population], non-negative magnitudes
    inhibitory: [source_population], True marks inhibitory source populations.
    """

    input_current_pA: torch.Tensor
    weights: torch.Tensor
    inhibitory: torch.Tensor
    dt_ms: float
    parameters: MacroRateParameters = MacroRateParameters()
    initial_state: MacroRateState | None = None

    def __post_init__(self) -> None:
        current = self.input_current_pA
        if current.ndim != 3 or min(current.shape) < 1:
            raise ValueError("input_current_pA must have shape [time, batch, population]")
        if not current.is_floating_point() or not torch.isfinite(current).all():
            raise ValueError("input_current_pA must be finite floating-point data")
        population_count = current.shape[2]
        if self.weights.shape != (population_count, population_count):
            raise ValueError("weights must have shape [population, population]")
        if self.inhibitory.shape != (population_count,) or self.inhibitory.dtype != torch.bool:
            raise ValueError("inhibitory must be a bool vector with one entry per population")
        if self.weights.device != current.device or self.weights.dtype != current.dtype:
            raise ValueError("weights must match input device and dtype")
        if self.inhibitory.device != current.device:
            raise ValueError("inhibitory must share the input device")
        if not torch.isfinite(self.weights).all() or torch.any(self.weights < 0):
            raise ValueError("weights must be finite non-negative magnitudes")
        if isinstance(self.dt_ms, bool) or not isinstance(self.dt_ms, (int, float)):
            raise TypeError("dt_ms must be numeric")
        if not math.isfinite(float(self.dt_ms)) or self.dt_ms <= 0:
            raise ValueError("dt_ms must be finite and positive")
        if self.dt_ms > min(self.parameters.tau_rate_ms, self.parameters.tau_adaptation_ms):
            raise ValueError("explicit Euler requires dt_ms <= both time constants")
        if self.initial_state is not None:
            expected = (current.shape[1], population_count)
            if self.initial_state.activity_hz.shape != expected:
                raise ValueError("initial activity shape does not match [batch, population]")
            if self.initial_state.adaptation.shape != expected:
                raise ValueError("initial adaptation shape does not match [batch, population]")
            for tensor in (self.initial_state.activity_hz, self.initial_state.adaptation):
                if tensor.device != current.device or tensor.dtype != current.dtype:
                    raise ValueError("initial state must match input device and dtype")
                if not torch.isfinite(tensor).all():
                    raise ValueError("initial state must be finite")
            if torch.any(self.initial_state.activity_hz < 0) or torch.any(
                self.initial_state.activity_hz > self.parameters.maximum_rate_hz
            ):
                raise ValueError("initial activity is outside the configured rate range")
            if isinstance(self.initial_state.logical_step, bool) or not isinstance(
                self.initial_state.logical_step, int
            ) or self.initial_state.logical_step < 0:
                raise ValueError("initial logical_step must be a non-negative integer")


@dataclass
class MacroRateResult:
    activity_hz: torch.Tensor
    adaptation: torch.Tensor
    final_state: MacroRateState
    metadata: dict[str, object]


def _macro_fingerprint(request: MacroRateRequest) -> str:
    parameters = {
        "model": "wilson-cowan-rate-euler-v1",
        "dt_ms": float(request.dt_ms),
        "parameters": {
            key: float(value) for key, value in vars(request.parameters).items()
        },
    }
    digest = hashlib.sha256(
        json.dumps(parameters, sort_keys=True, separators=(",", ":")).encode("utf-8")
    )
    for tensor in (request.weights, request.inhibitory):
        value = tensor.detach().to(device="cpu").contiguous()
        digest.update(str(value.dtype).encode("ascii"))
        digest.update(value.numpy().tobytes())
    return digest.hexdigest()


class MacroRatePopulation:
    """Vectorized Wilson-Cowan-style rate dynamics for coarse circuit groups."""

    def simulate(self, request: MacroRateRequest) -> MacroRateResult:
        current = request.input_current_pA
        time_steps, batch_size, population_count = current.shape
        fingerprint = _macro_fingerprint(request)
        if request.initial_state is None:
            activity = current.new_zeros((batch_size, population_count))
            adaptation = current.new_zeros((batch_size, population_count))
            logical_step = 0
        else:
            state = request.initial_state
            if state.config_fingerprint != fingerprint:
                raise ValueError("initial state configuration does not match request")
            activity = state.activity_hz
            adaptation = state.adaptation
            logical_step = state.logical_step

        signs = torch.where(
            request.inhibitory,
            current.new_tensor(-1.0),
            current.new_tensor(1.0),
        )
        signed_weights = request.weights * signs.unsqueeze(0)
        rates = []
        adaptations = []
        params = request.parameters
        for external in current.unbind(0):
            recurrent_drive = activity @ signed_weights.transpose(0, 1)
            drive = (
                external
                + recurrent_drive
                - params.adaptation_gain_pA * adaptation
            )
            target = params.maximum_rate_hz * torch.sigmoid(
                params.gain_per_pA * (drive - params.threshold_pA)
            )
            activity = activity + (float(request.dt_ms) / params.tau_rate_ms) * (
                target - activity
            )
            adaptation = adaptation + (
                float(request.dt_ms) / params.tau_adaptation_ms
            ) * (activity - adaptation)
            rates.append(activity)
            adaptations.append(adaptation)

        final_state = MacroRateState(
            activity_hz=activity,
            adaptation=adaptation,
            logical_step=logical_step + time_steps,
            config_fingerprint=fingerprint,
        )
        return MacroRateResult(
            activity_hz=torch.stack(rates),
            adaptation=torch.stack(adaptations),
            final_state=final_state,
            metadata={
                "model": "wilson-cowan-rate-euler-v1",
                "resolution_tier": "MACRO",
                "time_steps": time_steps,
                "batch_size": batch_size,
                "population_count": population_count,
                "dt_ms": float(request.dt_ms),
                "initial_logical_step": logical_step,
                "final_logical_step": logical_step + time_steps,
                "state_variables": ["population_activity_hz", "adaptation"],
                "individual_spikes_represented": False,
            },
        )


class MacroRateTierExecutor:
    """Adapter allowing MacroRatePopulation to run in AdaptiveMultiScaleRuntime."""

    def __init__(self, population: MacroRatePopulation | None = None) -> None:
        self.population = population or MacroRatePopulation()

    def execute(self, context: TierExecutionContext) -> TierExecutionResult:
        if context.tier != ResolutionTier.MACRO:
            raise ValueError("MacroRateTierExecutor only supports the MACRO tier")
        if not isinstance(context.payload, MacroRateRequest):
            raise TypeError("MACRO payload must be a MacroRateRequest")
        request = context.payload
        if context.state is not None:
            if not isinstance(context.state, MacroRateState):
                raise TypeError("MACRO runtime state must be MacroRateState")
            if request.initial_state is not None:
                raise ValueError("state must be supplied either in context or payload, not both")
            request = MacroRateRequest(
                input_current_pA=request.input_current_pA,
                weights=request.weights,
                inhibitory=request.inhibitory,
                dt_ms=request.dt_ms,
                parameters=request.parameters,
                initial_state=context.state,
            )
        if request.initial_state is not None and (
            request.initial_state.logical_step != context.logical_step
            or request.initial_state.config_fingerprint != context.config_fingerprint
        ):
            raise ValueError("MACRO payload state does not match execution context")
        result = self.population.simulate(request)
        return TierExecutionResult(
            output={
                "activity_hz": result.activity_hz,
                "adaptation": result.adaptation,
                "metadata": result.metadata,
            },
            state=result.final_state,
            logical_step=result.final_state.logical_step,
            config_fingerprint=result.final_state.config_fingerprint,
        )
