"""Explicit conversion of cortical analog activities into spike events.

This is a configurable engineering bridge, not a claim that an ANN activation
is itself a biological spike or a replacement for a membrane-dynamics model.
"""
from __future__ import annotations

from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class CorticalActivityEvents:
    pre_spikes: torch.Tensor
    post_spikes: torch.Tensor

    def __post_init__(self) -> None:
        if self.pre_spikes.dtype != torch.bool or self.post_spikes.dtype != torch.bool:
            raise TypeError("cortical events must use boolean tensors")
        if self.pre_spikes.ndim != 2 or self.post_spikes.ndim != 2:
            raise ValueError("cortical events must have [batch, neuron] shape")
        if self.pre_spikes.shape != self.post_spikes.shape:
            raise ValueError("pre and post event shapes must match")
        if self.pre_spikes.device != self.post_spikes.device:
            raise ValueError("pre and post events must share a device")


@dataclass(frozen=True)
class ThresholdActivitySpikeEncoder:
    """Deterministic magnitude-threshold encoder for analog expert activity.

    A neuron emits an event when its absolute activity reaches threshold.
    Magnitude coding intentionally discards sign; callers that need signed
    event channels should use a separate explicitly modeled population.
    """

    threshold: float = 0.1

    def __post_init__(self) -> None:
        if isinstance(self.threshold, bool) or not isinstance(self.threshold, (int, float)):
            raise TypeError("threshold must be a numeric scalar")
        if not torch.isfinite(torch.tensor(float(self.threshold), dtype=torch.float64)).item():
            raise ValueError("threshold must be finite")
        if self.threshold < 0:
            raise ValueError("threshold must be non-negative")

    def encode(
        self, pre_activity: torch.Tensor, post_activity: torch.Tensor
    ) -> CorticalActivityEvents:
        if not torch.is_tensor(pre_activity) or not torch.is_tensor(post_activity):
            raise TypeError("activities must be torch tensors")
        if pre_activity.ndim != 2 or post_activity.ndim != 2:
            raise ValueError("activities must have [batch, neuron] shape")
        if pre_activity.shape != post_activity.shape:
            raise ValueError("pre and post activity shapes must match")
        if pre_activity.device != post_activity.device:
            raise ValueError("pre and post activities must share a device")
        if not pre_activity.is_floating_point() or not post_activity.is_floating_point():
            raise TypeError("activities must use floating-point tensors")
        if pre_activity.dtype != post_activity.dtype:
            raise ValueError("pre and post activities must share a dtype")
        if not torch.isfinite(pre_activity).all() or not torch.isfinite(post_activity).all():
            raise ValueError("activities must be finite")
        threshold = float(self.threshold)
        return CorticalActivityEvents(
            pre_spikes=pre_activity.detach().abs() >= threshold,
            post_spikes=post_activity.detach().abs() >= threshold,
        )


__all__ = ["CorticalActivityEvents", "ThresholdActivitySpikeEncoder"]
