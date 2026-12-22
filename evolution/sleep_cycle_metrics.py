"""Bounded longitudinal metrics for completed autonomous sleep cycles.

Wall-clock timings are operational measurements, not hardware-independent
compute or energy estimates. Replay success counts only traces actually
attempted by the replay runner.
"""
from __future__ import annotations

import math
import statistics
from typing import Any, Mapping, Optional


class SleepCycleMetrics:
    """Checkpointable, bounded history of completed sleep/consolidation cycles."""

    SCHEMA_VERSION = 1

    def __init__(self, history_limit: int = 128) -> None:
        if isinstance(history_limit, bool) or not isinstance(history_limit, int) or history_limit < 1:
            raise ValueError("history_limit must be a positive integer")
        self.history_limit = history_limit
        self._history: list[dict[str, Any]] = []

    @property
    def history(self) -> tuple[dict[str, Any], ...]:
        return tuple(dict(item) for item in self._history)

    @staticmethod
    def _finite_nonnegative(name: str, value: Any) -> float:
        if isinstance(value, bool):
            raise ValueError(f"{name} must be finite and non-negative")
        try:
            result = float(value)
        except (TypeError, ValueError, OverflowError) as exc:
            raise ValueError(f"{name} must be finite and non-negative") from exc
        if not math.isfinite(result) or result < 0:
            raise ValueError(f"{name} must be finite and non-negative")
        return result

    @staticmethod
    def _count(name: str, value: Any) -> int:
        if isinstance(value, bool) or not isinstance(value, int) or value < 0:
            raise ValueError(f"{name} must be a non-negative integer")
        return value

    def record(
        self,
        *,
        cycle_index: int,
        step_index: int,
        sleep_pressure: float,
        replayed_traces: int,
        skipped_traces: int,
        transfer_examples: int = 0,
        transfer_optimizer_steps: int = 0,
        transfer_initial_loss: Optional[float] = None,
        transfer_final_loss: Optional[float] = None,
        promotion_evaluated: bool = False,
        promoted: bool = False,
        relative_improvement: Optional[float] = None,
        required_improvement: Optional[float] = None,
        promotion_evaluation_seconds: float = 0.0,
        cycle_wall_seconds: float = 0.0,
    ) -> None:
        cycle_index = self._count("cycle_index", cycle_index)
        step_index = self._count("step_index", step_index)
        replayed_traces = self._count("replayed_traces", replayed_traces)
        skipped_traces = self._count("skipped_traces", skipped_traces)
        transfer_examples = self._count("transfer_examples", transfer_examples)
        transfer_optimizer_steps = self._count("transfer_optimizer_steps", transfer_optimizer_steps)
        sleep_pressure = self._finite_nonnegative("sleep_pressure", sleep_pressure)
        if sleep_pressure > 1:
            raise ValueError("sleep_pressure must be within [0, 1]")
        if not isinstance(promotion_evaluated, bool) or not isinstance(promoted, bool):
            raise ValueError("promotion flags must be boolean")
        if promoted and not promotion_evaluated:
            raise ValueError("a promotion cannot succeed without an evaluation")
        if transfer_initial_loss is not None:
            transfer_initial_loss = self._finite_nonnegative("transfer_initial_loss", transfer_initial_loss)
        if transfer_final_loss is not None:
            transfer_final_loss = self._finite_nonnegative("transfer_final_loss", transfer_final_loss)
        if relative_improvement is not None:
            relative_improvement = float(relative_improvement)
            if not math.isfinite(relative_improvement):
                raise ValueError("relative_improvement must be finite")
        if required_improvement is not None:
            required_improvement = self._finite_nonnegative("required_improvement", required_improvement)
        promotion_evaluation_seconds = self._finite_nonnegative(
            "promotion_evaluation_seconds", promotion_evaluation_seconds
        )
        cycle_wall_seconds = self._finite_nonnegative("cycle_wall_seconds", cycle_wall_seconds)
        if not promotion_evaluated and (
            relative_improvement is not None or required_improvement is not None
            or promotion_evaluation_seconds != 0
        ):
            raise ValueError("promotion metrics require a completed promotion evaluation")

        record = {
            "cycle_index": cycle_index,
            "step_index": step_index,
            "sleep_pressure": sleep_pressure,
            "replayed_traces": replayed_traces,
            "skipped_traces": skipped_traces,
            "transfer_examples": transfer_examples,
            "transfer_optimizer_steps": transfer_optimizer_steps,
            "transfer_initial_loss": transfer_initial_loss,
            "transfer_final_loss": transfer_final_loss,
            "promotion_evaluated": promotion_evaluated,
            "promoted": promoted,
            "relative_improvement": relative_improvement,
            "required_improvement": required_improvement,
            "promotion_evaluation_seconds": promotion_evaluation_seconds,
            "cycle_wall_seconds": cycle_wall_seconds,
        }
        if self._history and cycle_index <= self._history[-1]["cycle_index"]:
            raise ValueError("cycle_index must be strictly increasing")
        self._history.append(record)
        del self._history[:-self.history_limit]

    def longitudinal_metrics(self) -> dict[str, int | float]:
        history = self._history
        attempted = sum(item["replayed_traces"] + item["skipped_traces"] for item in history)
        evaluated = [item for item in history if item["promotion_evaluated"]]
        improvements = [item["relative_improvement"] for item in evaluated
                        if item["relative_improvement"] is not None]
        cycle_times = [item["cycle_wall_seconds"] for item in history]
        return {
            "cycle_count": len(history),
            "total_replayed_traces": sum(item["replayed_traces"] for item in history),
            "total_skipped_traces": sum(item["skipped_traces"] for item in history),
            "replay_success_rate": (
                sum(item["replayed_traces"] for item in history) / attempted if attempted else 0.0
            ),
            "cortical_transfer_cycles": sum(item["transfer_examples"] > 0 for item in history),
            "cortical_transfer_examples": sum(item["transfer_examples"] for item in history),
            "cortical_optimizer_steps": sum(item["transfer_optimizer_steps"] for item in history),
            "promotion_evaluation_count": len(evaluated),
            "promotion_count": sum(item["promoted"] for item in evaluated),
            "promotion_rate": (
                sum(item["promoted"] for item in evaluated) / len(evaluated) if evaluated else 0.0
            ),
            "median_relative_improvement": (
                float(statistics.median(improvements)) if improvements else 0.0
            ),
            "total_promotion_evaluation_seconds": sum(
                item["promotion_evaluation_seconds"] for item in evaluated
            ),
            "total_cycle_wall_seconds": sum(cycle_times),
            "median_cycle_wall_seconds": (
                float(statistics.median(cycle_times)) if cycle_times else 0.0
            ),
            "mean_cycle_wall_seconds": (
                float(statistics.fmean(cycle_times)) if cycle_times else 0.0
            ),
        }

    def state_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.SCHEMA_VERSION,
            "history_limit": self.history_limit,
            "history": [dict(item) for item in self._history],
        }

    def load_state_dict(self, payload: Mapping[str, Any]) -> None:
        if not isinstance(payload, Mapping) or payload.get("schema_version") != self.SCHEMA_VERSION:
            raise ValueError("unsupported sleep cycle metrics schema")
        if payload.get("history_limit") != self.history_limit:
            raise ValueError("sleep cycle metrics history limit mismatch")
        history = payload.get("history")
        if not isinstance(history, list) or len(history) > self.history_limit:
            raise ValueError("invalid sleep cycle metrics history")
        restored = SleepCycleMetrics(self.history_limit)
        for item in history:
            if not isinstance(item, Mapping):
                raise ValueError("invalid sleep cycle metrics record")
            restored.record(**dict(item))
        self._history = restored._history


__all__ = ["SleepCycleMetrics"]
