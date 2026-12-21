"""Matched timestep-convergence evaluation for neural simulation traces.

Runs must share model, input, and initial-state fingerprints. This measures
numerical agreement between successively finer fixed-step runs; it does not
establish biological validity or prove asymptotic convergence.
"""
from __future__ import annotations

from bisect import bisect_right
from dataclasses import dataclass
import math
from typing import Optional, Tuple


@dataclass(frozen=True)
class TimestepRun:
    """One fixed-step recording; voltage is indexed [neuron][sample]."""

    dt_ms: float
    sample_times_ms: Tuple[float, ...]
    voltage_by_neuron_mV: Tuple[Tuple[float, ...], ...]
    model_fingerprint: str
    initial_state_fingerprint: str
    stimulus_fingerprint: str
    spike_times_by_neuron_ms: Optional[Tuple[Tuple[float, ...], ...]] = None

    def __post_init__(self) -> None:
        if isinstance(self.dt_ms, bool) or not isinstance(self.dt_ms, (int, float)):
            raise ValueError("dt_ms must be numeric")
        if not math.isfinite(float(self.dt_ms)) or self.dt_ms <= 0:
            raise ValueError("dt_ms must be finite and positive")
        if not isinstance(self.sample_times_ms, tuple) or len(self.sample_times_ms) < 2:
            raise ValueError("sample_times_ms must contain at least two samples")
        if not isinstance(self.voltage_by_neuron_mV, tuple) or not self.voltage_by_neuron_mV:
            raise ValueError("voltage_by_neuron_mV must contain at least one neuron")
        for name in ("model_fingerprint", "initial_state_fingerprint", "stimulus_fingerprint"):
            value = getattr(self, name)
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"{name} must be a non-empty string")

        times = self.sample_times_ms
        if any(isinstance(t, bool) or not isinstance(t, (int, float)) or not math.isfinite(float(t)) for t in times):
            raise ValueError("sample times must be finite numeric values")
        if any(right <= left for left, right in zip(times, times[1:])):
            raise ValueError("sample times must be strictly increasing")
        spacing_tolerance = max(1e-9, float(self.dt_ms) * 1e-6)
        if any(abs((right - left) - self.dt_ms) > spacing_tolerance for left, right in zip(times, times[1:])):
            raise ValueError("sample-time spacing must match dt_ms")

        neuron_count = len(self.voltage_by_neuron_mV)
        for neuron_index, trace in enumerate(self.voltage_by_neuron_mV):
            if not isinstance(trace, tuple) or len(trace) != len(times):
                raise ValueError(f"voltage trace {neuron_index} must match the sample count")
            if any(isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(float(value)) for value in trace):
                raise ValueError(f"voltage trace {neuron_index} must contain finite numeric values")

        spikes = self.spike_times_by_neuron_ms
        if spikes is not None:
            if not isinstance(spikes, tuple) or len(spikes) != neuron_count:
                raise ValueError("spike_times_by_neuron_ms must match the neuron count")
            start, end = float(times[0]), float(times[-1])
            for neuron_index, train in enumerate(spikes):
                if not isinstance(train, tuple):
                    raise ValueError("each spike train must be a tuple")
                previous = -math.inf
                for spike in train:
                    if isinstance(spike, bool) or not isinstance(spike, (int, float)) or not math.isfinite(float(spike)) or spike < start or spike > end:
                        raise ValueError(f"spike time for neuron {neuron_index} is outside the recorded interval")
                    if spike < previous:
                        raise ValueError(f"spike train {neuron_index} must be sorted")
                    previous = float(spike)


@dataclass(frozen=True)
class TimestepComparison:
    coarse_dt_ms: float
    fine_dt_ms: float
    voltage_rmse_mV: float
    voltage_max_abs_error_mV: float
    spike_count_mismatch: Optional[int]
    spike_max_abs_time_error_ms: Optional[float]
    converged: bool


@dataclass(frozen=True)
class TimestepConvergenceReport:
    comparisons: Tuple[TimestepComparison, ...]
    voltage_rmse_tolerance_mV: float
    voltage_max_error_tolerance_mV: float
    spike_time_tolerance_ms: float
    converged: bool
    finest_pair_converged: bool


def _validate_tolerance(name: str, value: float) -> None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be numeric")
    if not math.isfinite(float(value)) or value <= 0:
        raise ValueError(f"{name} must be finite and positive")


def _interpolate(times: Tuple[float, ...], values: Tuple[float, ...], target: float) -> float:
    if target < times[0] or target > times[-1]:
        raise ValueError("runs must cover the same recorded time interval")
    right = bisect_right(times, target)
    if right == 0:
        return float(values[0])
    if right >= len(times):
        return float(values[-1])
    left = right - 1
    t0, t1 = float(times[left]), float(times[right])
    if target == t0:
        return float(values[left])
    fraction = (target - t0) / (t1 - t0)
    return float(values[left]) + fraction * (float(values[right]) - float(values[left]))


def _compare_pair(coarse: TimestepRun, fine: TimestepRun, *, voltage_rmse_tolerance_mV: float,
                  voltage_max_error_tolerance_mV: float, spike_time_tolerance_ms: float) -> TimestepComparison:
    if coarse.dt_ms <= fine.dt_ms:
        raise ValueError("coarse run must have a larger timestep than fine run")
    if len(coarse.voltage_by_neuron_mV) != len(fine.voltage_by_neuron_mV):
        raise ValueError("runs must record the same neuron count")
    if coarse.sample_times_ms[0] != fine.sample_times_ms[0] or coarse.sample_times_ms[-1] != fine.sample_times_ms[-1]:
        raise ValueError("runs must cover the same recorded time interval")

    squared_errors = []
    max_error = 0.0
    for coarse_trace, fine_trace in zip(coarse.voltage_by_neuron_mV, fine.voltage_by_neuron_mV):
        for time_ms, coarse_value in zip(coarse.sample_times_ms, coarse_trace):
            reference_value = _interpolate(fine.sample_times_ms, fine_trace, float(time_ms))
            error = abs(float(coarse_value) - reference_value)
            squared_errors.append(error * error)
            max_error = max(max_error, error)
    rmse = math.sqrt(sum(squared_errors) / len(squared_errors))

    count_mismatch: Optional[int] = None
    max_spike_error: Optional[float] = None
    if coarse.spike_times_by_neuron_ms is not None:
        if fine.spike_times_by_neuron_ms is None:
            raise ValueError("all runs must either provide spike trains or omit them")
        count_mismatch = 0
        paired_errors = []
        for coarse_train, fine_train in zip(coarse.spike_times_by_neuron_ms, fine.spike_times_by_neuron_ms):
            count_mismatch += abs(len(coarse_train) - len(fine_train))
            paired_errors.extend(abs(float(left) - float(right)) for left, right in zip(coarse_train, fine_train))
        max_spike_error = max(paired_errors) if paired_errors else 0.0

    spike_ok = count_mismatch is None or (
        count_mismatch == 0 and max_spike_error is not None and max_spike_error <= spike_time_tolerance_ms
    )
    passed = rmse <= voltage_rmse_tolerance_mV and max_error <= voltage_max_error_tolerance_mV and spike_ok
    return TimestepComparison(float(coarse.dt_ms), float(fine.dt_ms), rmse, max_error,
                              count_mismatch, max_spike_error, passed)


def evaluate_timestep_convergence(
    runs: Tuple[TimestepRun, ...],
    *,
    voltage_rmse_tolerance_mV: float = 0.5,
    voltage_max_error_tolerance_mV: float = 2.0,
    spike_time_tolerance_ms: float = 0.25,
) -> TimestepConvergenceReport:
    """Compare at least three matched runs; require agreement at fine scales.

    The finer voltage trace is linearly interpolated onto the coarser sample
    times. Overall convergence requires both adjacent comparisons among the
    three finest resolutions to pass. This is a finite-resolution criterion,
    not a mathematical proof of asymptotic convergence.
    """
    if not isinstance(runs, tuple) or len(runs) < 3:
        raise ValueError("at least three timestep runs are required")
    _validate_tolerance("voltage_rmse_tolerance_mV", voltage_rmse_tolerance_mV)
    _validate_tolerance("voltage_max_error_tolerance_mV", voltage_max_error_tolerance_mV)
    _validate_tolerance("spike_time_tolerance_ms", spike_time_tolerance_ms)

    ordered = tuple(sorted(runs, key=lambda run: run.dt_ms, reverse=True))
    if len({float(run.dt_ms) for run in ordered}) != len(ordered):
        raise ValueError("each run must use a distinct timestep")
    first = ordered[0]
    for run in ordered[1:]:
        if (run.model_fingerprint != first.model_fingerprint
                or run.initial_state_fingerprint != first.initial_state_fingerprint
                or run.stimulus_fingerprint != first.stimulus_fingerprint):
            raise ValueError("runs must share model, initial-state, and stimulus fingerprints")
        if len(run.voltage_by_neuron_mV) != len(first.voltage_by_neuron_mV):
            raise ValueError("runs must record the same neuron count")
        if run.sample_times_ms[0] != first.sample_times_ms[0] or run.sample_times_ms[-1] != first.sample_times_ms[-1]:
            raise ValueError("runs must cover the same recorded time interval")
        if (run.spike_times_by_neuron_ms is None) != (first.spike_times_by_neuron_ms is None):
            raise ValueError("all runs must either provide spike trains or omit them")

    comparisons = tuple(
        _compare_pair(coarse, fine,
            voltage_rmse_tolerance_mV=float(voltage_rmse_tolerance_mV),
            voltage_max_error_tolerance_mV=float(voltage_max_error_tolerance_mV),
            spike_time_tolerance_ms=float(spike_time_tolerance_ms))
        for coarse, fine in zip(ordered, ordered[1:])
    )
    finest_pair = comparisons[-1]
    converged = len(comparisons) >= 2 and all(item.converged for item in comparisons[-2:])
    return TimestepConvergenceReport(
        comparisons, float(voltage_rmse_tolerance_mV), float(voltage_max_error_tolerance_mV),
        float(spike_time_tolerance_ms), converged, finest_pair.converged
    )
