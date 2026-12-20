"""Current-clamp trace analysis for rheobase and spike-frequency adaptation."""
from __future__ import annotations

from dataclasses import dataclass
import math
from statistics import fmean, pstdev
from typing import Optional, Tuple

from evaluation.biological_physiology import EvidenceProvenance


@dataclass(frozen=True)
class CurrentClampProtocol:
    duration_ms: float
    baseline_ms: Tuple[float, float]
    stimulus_ms: Tuple[float, float]
    spike_threshold_mV: float = -20.0
    minimum_spike_interval_ms: float = 1.0

    def __post_init__(self) -> None:
        if not math.isfinite(self.duration_ms) or self.duration_ms <= 0:
            raise ValueError("duration_ms must be finite and positive")
        for name, window in (("baseline_ms", self.baseline_ms), ("stimulus_ms", self.stimulus_ms)):
            if len(window) != 2:
                raise ValueError(f"{name} must contain start and end")
            start, end = window
            if not (math.isfinite(start) and math.isfinite(end)):
                raise ValueError(f"{name} bounds must be finite")
            if start < 0 or end <= start or end > self.duration_ms:
                raise ValueError(f"{name} must lie within protocol duration")
        if self.baseline_ms[1] > self.stimulus_ms[0]:
            raise ValueError("baseline and stimulus windows must not overlap or be reversed")
        if not math.isfinite(self.spike_threshold_mV):
            raise ValueError("spike_threshold_mV must be finite")
        if not math.isfinite(self.minimum_spike_interval_ms) or self.minimum_spike_interval_ms < 0:
            raise ValueError("minimum_spike_interval_ms must be finite and non-negative")


@dataclass(frozen=True)
class CurrentClampTrace:
    cell_id: str
    trial_id: str
    injected_current_pA: float
    time_ms: Tuple[float, ...]
    voltage_mV: Tuple[float, ...]
    protocol: CurrentClampProtocol

    def __post_init__(self) -> None:
        if not isinstance(self.cell_id, str) or not self.cell_id.strip():
            raise ValueError("cell_id must be non-empty")
        if not isinstance(self.trial_id, str) or not self.trial_id.strip():
            raise ValueError("trial_id must be non-empty")
        if isinstance(self.injected_current_pA, bool) or not math.isfinite(self.injected_current_pA):
            raise ValueError("injected_current_pA must be finite")
        if not isinstance(self.time_ms, tuple) or not isinstance(self.voltage_mV, tuple):
            raise ValueError("time_ms and voltage_mV must be tuples")
        if len(self.time_ms) < 3 or len(self.time_ms) != len(self.voltage_mV):
            raise ValueError("time_ms and voltage_mV must have equal lengths of at least three")
        previous = -math.inf
        for time_value in self.time_ms:
            if isinstance(time_value, bool) or not isinstance(time_value, (int, float)):
                raise ValueError("sample times must be numeric")
            if not math.isfinite(float(time_value)) or time_value <= previous:
                raise ValueError("sample times must be finite and strictly increasing")
            previous = float(time_value)
        for voltage in self.voltage_mV:
            if isinstance(voltage, bool) or not isinstance(voltage, (int, float)):
                raise ValueError("voltage samples must be numeric")
            if not math.isfinite(float(voltage)):
                raise ValueError("voltage samples must be finite")
        if abs(float(self.time_ms[0])) > 1e-9:
            raise ValueError("trace must begin at 0 ms")
        if abs(float(self.time_ms[-1]) - self.protocol.duration_ms) > 1e-6:
            raise ValueError("trace must end at protocol duration_ms")


@dataclass(frozen=True)
class CurrentClampSeries:
    traces: Tuple[CurrentClampTrace, ...]

    def __post_init__(self) -> None:
        if not isinstance(self.traces, tuple) or len(self.traces) < 2:
            raise ValueError("traces must contain at least two current levels")
        first = self.traces[0]
        if len({trace.trial_id for trace in self.traces}) != len(self.traces):
            raise ValueError("trial_id values must be unique")
        if any(trace.cell_id != first.cell_id for trace in self.traces):
            raise ValueError("all traces must belong to the same cell")
        if any(trace.protocol != first.protocol for trace in self.traces):
            raise ValueError("all traces must use an identical protocol")
        if any(trace.time_ms != first.time_ms for trace in self.traces):
            raise ValueError("all traces must use an identical sampling grid")
        levels = sorted({float(trace.injected_current_pA) for trace in self.traces})
        if len(levels) < 2:
            raise ValueError("at least two distinct current levels are required")


def _spike_times(trace: CurrentClampTrace) -> Tuple[float, ...]:
    start, end = trace.protocol.stimulus_ms
    threshold = trace.protocol.spike_threshold_mV
    refractory = trace.protocol.minimum_spike_interval_ms
    detected = []
    last_spike = -math.inf
    for index in range(1, len(trace.time_ms)):
        time_value = float(trace.time_ms[index])
        if not (start <= time_value < end):
            continue
        previous_voltage = float(trace.voltage_mV[index - 1])
        voltage = float(trace.voltage_mV[index])
        if previous_voltage < threshold <= voltage and time_value - last_spike >= refractory:
            detected.append(time_value)
            last_spike = time_value
    return tuple(detected)


def summarize_current_clamp_trace(trace: CurrentClampTrace) -> dict[str, object]:
    baseline_start, baseline_end = trace.protocol.baseline_ms
    stimulus_start, stimulus_end = trace.protocol.stimulus_ms
    baseline_values = [
        float(v) for t, v in zip(trace.time_ms, trace.voltage_mV)
        if baseline_start <= t < baseline_end
    ]
    stimulus_values = [
        float(v) for t, v in zip(trace.time_ms, trace.voltage_mV)
        if stimulus_start <= t < stimulus_end
    ]
    if not baseline_values or not stimulus_values:
        raise ValueError("sampling grid must contain samples in baseline and stimulus windows")
    spikes = _spike_times(trace)
    duration_seconds = (stimulus_end - stimulus_start) / 1000.0
    intervals = tuple(right - left for left, right in zip(spikes, spikes[1:]))
    adaptation = (
        (intervals[-1] - intervals[0]) / intervals[0]
        if len(intervals) >= 2 and intervals[0] > 0
        else None
    )
    isi_cv = (
        pstdev(intervals) / fmean(intervals)
        if len(intervals) >= 2 and fmean(intervals) > 0
        else None
    )
    return {
        "cell_id": trace.cell_id,
        "trial_id": trace.trial_id,
        "injected_current_pA": float(trace.injected_current_pA),
        "baseline_mean_voltage_mV": fmean(baseline_values),
        "stimulus_peak_voltage_mV": max(stimulus_values),
        "spike_times_ms": spikes,
        "spike_count": len(spikes),
        "firing_rate_hz": len(spikes) / duration_seconds,
        "interspike_intervals_ms": intervals,
        "isi_cv": isi_cv,
        "spike_frequency_adaptation_index": adaptation,
        "spike_threshold_mV": trace.protocol.spike_threshold_mV,
    }


def evaluate_current_clamp_series(
    series: CurrentClampSeries,
    *,
    minimum_responsive_fraction: float = 1.0,
    provenance: Optional[EvidenceProvenance] = None,
) -> dict[str, object]:
    if (
        isinstance(minimum_responsive_fraction, bool)
        or not isinstance(minimum_responsive_fraction, (int, float))
        or not math.isfinite(float(minimum_responsive_fraction))
        or not 0.0 < float(minimum_responsive_fraction) <= 1.0
    ):
        raise ValueError("minimum_responsive_fraction must be in (0, 1]")

    summaries = [summarize_current_clamp_trace(trace) for trace in series.traces]
    grouped: dict[float, list[dict[str, object]]] = {}
    for summary in summaries:
        grouped.setdefault(float(summary["injected_current_pA"]), []).append(summary)

    levels = []
    rheobase = None
    for current in sorted(grouped):
        trials = grouped[current]
        responsive = sum(int(item["spike_count"]) > 0 for item in trials)
        fraction = responsive / len(trials)
        rates = [float(item["firing_rate_hz"]) for item in trials]
        adaptations = [
            float(item["spike_frequency_adaptation_index"])
            for item in trials
            if item["spike_frequency_adaptation_index"] is not None
        ]
        level = {
            "injected_current_pA": current,
            "trial_count": len(trials),
            "responsive_trial_count": responsive,
            "responsive_fraction": fraction,
            "mean_firing_rate_hz": fmean(rates),
            "mean_adaptation_index": fmean(adaptations) if adaptations else None,
            "trial_summaries": trials,
        }
        levels.append(level)
        if rheobase is None and fraction >= minimum_responsive_fraction:
            rheobase = current

    evidence = None
    if provenance is not None:
        evidence = {
            "evidence_class": provenance.evidence_class,
            "description": provenance.description,
            "species": provenance.species,
            "dataset_id": provenance.dataset_id,
            "dataset_version": provenance.dataset_version,
            "record_id": provenance.record_id,
            "protocol": provenance.protocol,
            "transformation": provenance.transformation,
            "eligible_as_empirical_validation": provenance.evidence_class in {"measured", "derived"},
        }

    return {
        "schema_version": "1.0",
        "evaluation_type": "current_clamp_step_response",
        "cell_id": series.traces[0].cell_id,
        "rheobase": {
            "value_pA": rheobase,
            "minimum_responsive_fraction": float(minimum_responsive_fraction),
            "definition": "lowest tested current level meeting the responsive-trial fraction threshold",
            "is_continuous_threshold_estimate": False,
        },
        "current_levels": levels,
        "evidence": evidence,
        "interpretation": {
            "limitations": [
                "rheobase is bounded by tested current levels and the chosen spike threshold",
                "sampling interval and minimum spike interval affect detected spike counts",
                "adaptation index is unavailable when fewer than three spikes are detected",
                "one cell and protocol do not establish population-level physiology",
                "synthetic fixtures test software behavior, not biological validity",
            ],
        },
    }


__all__ = [
    "CurrentClampProtocol",
    "CurrentClampTrace",
    "CurrentClampSeries",
    "summarize_current_clamp_trace",
    "evaluate_current_clamp_series",
]
