"""Protocol-aware population physiology summaries.

These helpers report firing-rate relationships and stimulus-response curves.
They do not infer synaptic current balance or impose a universal monotonic
response law. Reference evidence and recording protocols remain caller-owned.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Tuple

from evaluation.biological_physiology import PopulationActivity, StimulusProtocol


_WINDOWS = {
    "baseline": "baseline_ms",
    "early": "early_ms",
    "late": "late_ms",
}


def _window(protocol: StimulusProtocol, name: str) -> Tuple[float, float]:
    if name not in _WINDOWS:
        raise ValueError(f"window must be one of {sorted(_WINDOWS)}")
    return getattr(protocol, _WINDOWS[name])


def _spike_count(activity: PopulationActivity, window: Tuple[float, float]) -> int:
    start, end = window
    return sum(
        1
        for train in activity.spikes_by_neuron_ms
        for spike in train
        if start <= spike < end
    )


def _population_rate_hz(activity: PopulationActivity, window: Tuple[float, float]) -> float:
    start, end = window
    duration_seconds = (end - start) / 1000.0
    return _spike_count(activity, window) / (
        len(activity.spikes_by_neuron_ms) * duration_seconds
    )


def _same_protocol(left: StimulusProtocol, right: StimulusProtocol) -> bool:
    return (
        left.duration_ms == right.duration_ms
        and left.baseline_ms == right.baseline_ms
        and left.early_ms == right.early_ms
        and left.late_ms == right.late_ms
    )


def evaluate_ei_population_balance(
    excitatory: PopulationActivity,
    inhibitory: PopulationActivity,
    *,
    window: str = "early",
) -> dict[str, object]:
    """Summarize E/I population firing rates without equating them to currents."""
    if excitatory.polarity != "excitatory":
        raise ValueError("excitatory activity must have excitatory polarity")
    if inhibitory.polarity != "inhibitory":
        raise ValueError("inhibitory activity must have inhibitory polarity")
    if excitatory.population_id == inhibitory.population_id:
        raise ValueError("excitatory and inhibitory populations must have distinct IDs")
    if not _same_protocol(excitatory.protocol, inhibitory.protocol):
        raise ValueError("E/I populations must use identical stimulus protocols")

    bounds = _window(excitatory.protocol, window)
    e_count = _spike_count(excitatory, bounds)
    i_count = _spike_count(inhibitory, bounds)
    e_size = len(excitatory.spikes_by_neuron_ms)
    i_size = len(inhibitory.spikes_by_neuron_ms)
    e_rate = _population_rate_hz(excitatory, bounds)
    i_rate = _population_rate_hz(inhibitory, bounds)
    total_rate = e_rate + i_rate

    return {
        "schema_version": "1.0",
        "evaluation_type": "ei_population_firing_rate_balance",
        "window": window,
        "window_ms": bounds,
        "excitatory": {
            "population_id": excitatory.population_id,
            "neuron_count": e_size,
            "spike_count": e_count,
            "population_mean_rate_hz": e_rate,
        },
        "inhibitory": {
            "population_id": inhibitory.population_id,
            "neuron_count": i_size,
            "spike_count": i_count,
            "population_mean_rate_hz": i_rate,
        },
        "derived": {
            "excitatory_to_inhibitory_rate_ratio": e_rate / i_rate if i_rate > 0 else None,
            "rate_difference_hz": e_rate - i_rate,
            "normalized_rate_imbalance": (
                (e_rate - i_rate) / total_rate if total_rate > 0 else None
            ),
            "excitatory_fraction_of_combined_population_rate": (
                e_rate / total_rate if total_rate > 0 else None
            ),
        },
        "interpretation": {
            "is_synaptic_current_balance": False,
            "limitations": [
                "population firing-rate balance is not excitatory/inhibitory synaptic-current balance",
                "rates are normalized within each population and do not correct for sampling bias",
                "cell-type composition, connectivity, synaptic weights and conductance kinetics are not represented",
            ],
        },
    }


@dataclass(frozen=True)
class StimulusResponsePoint:
    """One stimulus intensity and its recorded population spike activity."""

    intensity: float
    activity: PopulationActivity

    def __post_init__(self) -> None:
        if isinstance(self.intensity, bool) or not isinstance(self.intensity, (int, float)):
            raise ValueError("intensity must be numeric")
        if not math.isfinite(float(self.intensity)) or self.intensity < 0:
            raise ValueError("intensity must be finite and non-negative")


@dataclass(frozen=True)
class StimulusResponseCurve:
    """Ordered observations acquired under one named stimulus protocol."""

    intensity_unit: str
    points: Tuple[StimulusResponsePoint, ...]

    def __post_init__(self) -> None:
        if not isinstance(self.intensity_unit, str) or not self.intensity_unit.strip():
            raise ValueError("intensity_unit must be non-empty")
        if not isinstance(self.points, tuple) or len(self.points) < 2:
            raise ValueError("points must contain at least two observations")
        intensities = [float(point.intensity) for point in self.points]
        if any(right <= left for left, right in zip(intensities, intensities[1:])):
            raise ValueError("stimulus intensities must be strictly increasing")
        first = self.points[0].activity
        for point in self.points[1:]:
            activity = point.activity
            if activity.population_id != first.population_id:
                raise ValueError("all points must describe the same population")
            if activity.polarity != first.polarity:
                raise ValueError("all points must use the same population polarity")
            if not _same_protocol(activity.protocol, first.protocol):
                raise ValueError("all points must use identical stimulus protocols")


def summarize_stimulus_response_curve(
    curve: StimulusResponseCurve,
) -> dict[str, object]:
    """Return baseline, early response and evoked gain at each intensity."""
    first = curve.points[0].activity
    baseline_window = _window(first.protocol, "baseline")
    response_window = _window(first.protocol, "early")
    observations = []
    for point in curve.points:
        activity = point.activity
        baseline = _population_rate_hz(activity, baseline_window)
        response = _population_rate_hz(activity, response_window)
        observations.append({
            "intensity": float(point.intensity),
            "baseline_rate_hz": baseline,
            "early_response_rate_hz": response,
            "evoked_gain_hz": response - baseline,
            "neuron_count": len(activity.spikes_by_neuron_ms),
            "spike_count_in_response_window": _spike_count(activity, response_window),
        })
    return {
        "schema_version": "1.0",
        "evaluation_type": "population_stimulus_response_curve",
        "population_id": first.population_id,
        "polarity": first.polarity,
        "intensity_unit": curve.intensity_unit,
        "observations": observations,
        "interpretation": {
            "monotonicity_assumed": False,
            "limitations": [
                "curve describes population firing rates, not membrane-current or synaptic-input curves",
                "intensity calibration and stimulus delivery are external to this evaluator",
                "between-intensity uncertainty and trial-to-trial variability require repeated trials",
            ],
        },
    }


__all__ = [
    "StimulusResponsePoint",
    "StimulusResponseCurve",
    "evaluate_ei_population_balance",
    "summarize_stimulus_response_curve",
]
