"""Explicit signal-level coupling between Macro, Meso, and Micro models.

This module transfers observables, not simulator state. It never pretends that
population rates can reconstruct individual membrane voltages, spikes, or
dendritic compartment state.
"""
from __future__ import annotations

from dataclasses import dataclass
import math

import torch

from core.adaptive_resolution import ResolutionTier


class CrossScaleSignalError(ValueError):
    """Raised when a cross-scale signal violates its declared contract."""


@dataclass(frozen=True)
class CrossScaleSignal:
    """A time-aligned tensor with explicit resolution, meaning, and units.

    values has shape [time, batch, features]. logical_start_step is expressed
    in the source simulator's discrete steps; dt_ms describes the interval
    between adjacent samples.
    """

    values: torch.Tensor
    tier: ResolutionTier
    semantics: str
    units: str
    dt_ms: float
    logical_start_step: int = 0

    def __post_init__(self) -> None:
        if not isinstance(self.values, torch.Tensor):
            raise TypeError("values must be a torch.Tensor")
        if self.values.ndim != 3 or min(self.values.shape) < 1:
            raise CrossScaleSignalError("values must have shape [time, batch, features]")
        if not self.values.is_floating_point():
            raise CrossScaleSignalError("values must use a floating-point dtype")
        if not torch.isfinite(self.values).all():
            raise CrossScaleSignalError("values must be finite")
        if not isinstance(self.tier, ResolutionTier):
            raise TypeError("tier must be a ResolutionTier")
        for name in ("semantics", "units"):
            value = getattr(self, name)
            if not isinstance(value, str) or not value.strip():
                raise CrossScaleSignalError(f"{name} must be a non-empty string")
        if isinstance(self.dt_ms, bool) or not isinstance(self.dt_ms, (int, float)):
            raise TypeError("dt_ms must be numeric")
        if not math.isfinite(float(self.dt_ms)) or self.dt_ms <= 0:
            raise CrossScaleSignalError("dt_ms must be finite and positive")
        if isinstance(self.logical_start_step, bool) or not isinstance(
            self.logical_start_step, int
        ):
            raise TypeError("logical_start_step must be an integer")
        if self.logical_start_step < 0:
            raise CrossScaleSignalError("logical_start_step must be non-negative")

    @property
    def feature_count(self) -> int:
        return int(self.values.shape[2])

    @property
    def time_steps(self) -> int:
        return int(self.values.shape[0])


@dataclass(frozen=True)
class CrossScaleProjection:
    """A caller-calibrated linear mapping between two signal spaces.

    weights has shape [target_features, source_features]. The mapping is
    intentionally explicit: no biologically meaningful gain is inferred.
    """

    source_tier: ResolutionTier
    target_tier: ResolutionTier
    weights: torch.Tensor
    source_semantics: str
    source_units: str
    target_semantics: str
    target_units: str

    def __post_init__(self) -> None:
        if not isinstance(self.source_tier, ResolutionTier) or not isinstance(
            self.target_tier, ResolutionTier
        ):
            raise TypeError("source_tier and target_tier must be ResolutionTier")
        if self.source_tier == self.target_tier:
            raise CrossScaleSignalError("cross-scale projection requires different tiers")
        if not isinstance(self.weights, torch.Tensor) or self.weights.ndim != 2:
            raise CrossScaleSignalError("weights must be a rank-2 tensor")
        if min(self.weights.shape) < 1 or not self.weights.is_floating_point():
            raise CrossScaleSignalError("weights must be a non-empty floating-point matrix")
        if not torch.isfinite(self.weights).all():
            raise CrossScaleSignalError("weights must be finite")
        for name in (
            "source_semantics", "source_units", "target_semantics", "target_units"
        ):
            value = getattr(self, name)
            if not isinstance(value, str) or not value.strip():
                raise CrossScaleSignalError(f"{name} must be a non-empty string")

    def apply(self, signal: CrossScaleSignal) -> CrossScaleSignal:
        """Project aligned observables without changing time or simulator state."""
        if not isinstance(signal, CrossScaleSignal):
            raise TypeError("signal must be a CrossScaleSignal")
        if signal.tier != self.source_tier:
            raise CrossScaleSignalError("signal tier does not match projection source tier")
        if signal.semantics != self.source_semantics or signal.units != self.source_units:
            raise CrossScaleSignalError("signal semantics/units do not match projection contract")
        if signal.feature_count != self.weights.shape[1]:
            raise CrossScaleSignalError("signal feature count does not match projection weights")
        if signal.values.device != self.weights.device or signal.values.dtype != self.weights.dtype:
            raise CrossScaleSignalError("signal and projection weights must share device and dtype")
        projected = torch.matmul(signal.values, self.weights.transpose(0, 1))
        return CrossScaleSignal(
            values=projected,
            tier=self.target_tier,
            semantics=self.target_semantics,
            units=self.target_units,
            dt_ms=signal.dt_ms,
            logical_start_step=signal.logical_start_step,
        )


def spikes_to_rate(
    spikes: torch.Tensor,
    *,
    tier: ResolutionTier,
    dt_ms: float,
    bin_steps: int,
    logical_start_step: int = 0,
) -> CrossScaleSignal:
    """Convert binary spike samples [time, batch, neurons] to Hz in fixed bins.

    The trace length must be divisible by bin_steps so every output sample has
    the same temporal support. This operation aggregates events; it does not
    recover sub-bin spike timing.
    """
    if not isinstance(spikes, torch.Tensor) or spikes.ndim != 3:
        raise CrossScaleSignalError("spikes must have shape [time, batch, neurons]")
    if min(spikes.shape) < 1:
        raise CrossScaleSignalError("spikes must have non-empty dimensions")
    if spikes.dtype == torch.bool:
        values = spikes.to(dtype=torch.float32)
    elif spikes.is_floating_point():
        if not torch.isfinite(spikes).all() or torch.any(
            (spikes != 0) & (spikes != 1)
        ):
            raise CrossScaleSignalError("floating spike samples must contain only 0 or 1")
        values = spikes
    else:
        raise CrossScaleSignalError("spikes must be boolean or floating-point binary samples")
    if isinstance(bin_steps, bool) or not isinstance(bin_steps, int):
        raise TypeError("bin_steps must be an integer")
    if bin_steps < 1 or spikes.shape[0] % bin_steps:
        raise CrossScaleSignalError("time dimension must be divisible by positive bin_steps")
    if isinstance(dt_ms, bool) or not isinstance(dt_ms, (int, float)):
        raise TypeError("dt_ms must be numeric")
    if not math.isfinite(float(dt_ms)) or dt_ms <= 0:
        raise CrossScaleSignalError("dt_ms must be finite and positive")
    if not isinstance(tier, ResolutionTier):
        raise TypeError("tier must be a ResolutionTier")
    if isinstance(logical_start_step, bool) or not isinstance(logical_start_step, int):
        raise TypeError("logical_start_step must be an integer")
    if logical_start_step < 0:
        raise CrossScaleSignalError("logical_start_step must be non-negative")

    time_steps, batch_size, neuron_count = values.shape
    binned = values.reshape(
        time_steps // bin_steps, bin_steps, batch_size, neuron_count
    ).sum(dim=1)
    bin_duration_seconds = float(dt_ms) * bin_steps / 1000.0
    rates_hz = binned / bin_duration_seconds
    return CrossScaleSignal(
        values=rates_hz,
        tier=tier,
        semantics="population_firing_rate",
        units="Hz",
        dt_ms=float(dt_ms) * bin_steps,
        logical_start_step=logical_start_step,
    )
