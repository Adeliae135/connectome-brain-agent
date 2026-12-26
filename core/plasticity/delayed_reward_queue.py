"""Concurrent delayed-reward assignment over shared synaptic weights.

Eligibility belongs to an individual trial, while synaptic weights are shared
and updated online. A reward is joined to eligibility by trial ID. Crucially,
updates are applied to the queue's *current* weights at delivery time, never to
a stale per-trial weight snapshot.
"""
from __future__ import annotations

from dataclasses import dataclass
import math

import torch


@dataclass(frozen=True)
class DelayedRewardUpdate:
    trial_id: str
    applied: bool
    status: str
    delta_weights: torch.Tensor
    elapsed_steps: int | None = None


class DelayedRewardQueue:
    """Join trial-local eligibility with independently arriving reward events.

    Either side may arrive first. Unmatched eligibility and reward events are
    retained by trial ID until their counterpart arrives. Eligibility decays
    over elapsed simulation steps before a reward is applied.
    """

    def __init__(
        self,
        weights: torch.Tensor,
        *,
        learning_rate: float = 1.0,
        tau_eligibility_ms: float = 500.0,
        dt_ms: float = 1.0,
        weight_min: float = 0.0,
        weight_max: float = 1.0,
        max_pending: int = 100_000,
    ) -> None:
        if weights.ndim != 2 or not weights.is_floating_point():
            raise ValueError("weights must be a floating-point [batch, edge] tensor")
        if not torch.isfinite(weights).all():
            raise ValueError("weights must be finite")
        for name, value, allow_zero in (
            ("learning_rate", learning_rate, True),
            ("tau_eligibility_ms", tau_eligibility_ms, False),
            ("dt_ms", dt_ms, False),
            ("weight_min", weight_min, True),
            ("weight_max", weight_max, True),
        ):
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
                raise ValueError(f"{name} must be finite")
            if value < 0 or (not allow_zero and value == 0):
                raise ValueError(f"{name} is outside its valid range")
        if weight_min > weight_max:
            raise ValueError("weight_min must not exceed weight_max")
        if isinstance(max_pending, bool) or not isinstance(max_pending, int) or max_pending < 1:
            raise ValueError("max_pending must be a positive integer")
        self.weights = weights.detach().clone().contiguous()
        self.learning_rate = float(learning_rate)
        self.tau_eligibility_ms = float(tau_eligibility_ms)
        self.dt_ms = float(dt_ms)
        self.weight_min = float(weight_min)
        self.weight_max = float(weight_max)
        self.max_pending = max_pending
        self._eligibility: dict[str, tuple[torch.Tensor, int]] = {}
        self._rewards: dict[str, tuple[float, int]] = {}
        self._completed: set[str] = set()
        self.applied_updates = 0
        self.peak_pending = 0

    @property
    def pending_count(self) -> int:
        return len(self._eligibility) + len(self._rewards)

    @staticmethod
    def _validate_id(trial_id: str) -> None:
        if not isinstance(trial_id, str) or not trial_id.strip():
            raise ValueError("trial_id must be a non-empty string")

    @staticmethod
    def _validate_step(step: int, name: str) -> None:
        if isinstance(step, bool) or not isinstance(step, int) or step < 0:
            raise ValueError(f"{name} must be a non-negative integer")

    def _track_pending(self) -> None:
        count = self.pending_count
        if count > self.max_pending:
            raise RuntimeError("delayed reward queue exceeded max_pending")
        self.peak_pending = max(self.peak_pending, count)

    def _empty_delta(self) -> torch.Tensor:
        return torch.zeros_like(self.weights)

    def _apply(
        self,
        trial_id: str,
        eligibility: torch.Tensor,
        created_step: int,
        modulator: float,
        delivery_step: int,
    ) -> DelayedRewardUpdate:
        # If reward predates this trial's eligibility, it waits for the trace;
        # there is no trace to decay during the time before it was created.
        elapsed = max(0, delivery_step - created_step)
        decayed = eligibility * math.exp(-(elapsed * self.dt_ms) / self.tau_eligibility_ms)
        proposed = self.learning_rate * modulator * decayed
        updated = (self.weights + proposed).clamp(self.weight_min, self.weight_max)
        delta = updated - self.weights
        self.weights.copy_(updated)
        self._completed.add(trial_id)
        self.applied_updates += 1
        return DelayedRewardUpdate(trial_id, True, "applied", delta, elapsed)

    def record_eligibility(
        self,
        trial_id: str,
        eligibility: torch.Tensor,
        *,
        current_step: int,
    ) -> DelayedRewardUpdate:
        """Register a trial's local eligibility trace."""
        self._validate_id(trial_id)
        self._validate_step(current_step, "current_step")
        if trial_id in self._completed or trial_id in self._eligibility:
            raise ValueError("trial_id already has eligibility or is completed")
        if eligibility.shape != self.weights.shape:
            raise ValueError("eligibility must have the same shape as shared weights")
        if eligibility.device != self.weights.device or eligibility.dtype != self.weights.dtype:
            raise ValueError("eligibility must match shared weight device and dtype")
        if not eligibility.is_floating_point() or not torch.isfinite(eligibility).all():
            raise ValueError("eligibility must be finite and floating point")
        waiting_reward = self._rewards.pop(trial_id, None)
        if waiting_reward is not None:
            modulator, reward_step = waiting_reward
            result = self._apply(trial_id, eligibility.detach().clone(), current_step, modulator, reward_step)
            return result
        self._eligibility[trial_id] = (eligibility.detach().clone(), current_step)
        self._track_pending()
        return DelayedRewardUpdate(trial_id, False, "awaiting_reward", self._empty_delta())

    def deliver_reward(
        self,
        trial_id: str,
        modulator: float,
        *,
        current_step: int,
    ) -> DelayedRewardUpdate:
        """Deliver a third-factor signal to the matching trial ID."""
        self._validate_id(trial_id)
        self._validate_step(current_step, "current_step")
        if isinstance(modulator, bool) or not isinstance(modulator, (int, float)) or not math.isfinite(modulator):
            raise ValueError("modulator must be a finite scalar")
        if trial_id in self._completed or trial_id in self._rewards:
            raise ValueError("trial_id already received a reward or is completed")
        pending = self._eligibility.pop(trial_id, None)
        if pending is not None:
            eligibility, created_step = pending
            if current_step < created_step:
                raise ValueError("reward cannot be delivered before eligibility creation step")
            return self._apply(trial_id, eligibility, created_step, float(modulator), current_step)
        self._rewards[trial_id] = (float(modulator), current_step)
        self._track_pending()
        return DelayedRewardUpdate(trial_id, False, "awaiting_eligibility", self._empty_delta())
