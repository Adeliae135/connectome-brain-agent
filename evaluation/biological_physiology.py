"""Evidence-traceable physiological evaluation for spiking populations.

This module computes descriptive activity statistics and compares them with
explicitly sourced reference intervals. It does not infer missing biology,
fit parameters, or certify a model as biologically realistic.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from statistics import fmean, pstdev
from types import MappingProxyType
from typing import Mapping, Optional, Tuple


_ALLOWED_EVIDENCE = {
    "measured", "derived", "population_prior", "model_assumption",
    "synthetic", "unknown",
}
_EMPIRICAL_EVIDENCE = {"measured", "derived"}


@dataclass(frozen=True)
class EvidenceProvenance:
    """Traceable origin of a physiological reference set."""

    evidence_class: str
    description: str
    species: str
    dataset_id: Optional[str] = None
    dataset_version: Optional[str] = None
    record_id: Optional[str] = None
    protocol: Optional[str] = None
    transformation: Optional[str] = None

    def __post_init__(self) -> None:
        if self.evidence_class not in _ALLOWED_EVIDENCE:
            raise ValueError(f"evidence_class must be one of {sorted(_ALLOWED_EVIDENCE)}")
        for name in ("description", "species"):
            value = getattr(self, name)
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"{name} must be a non-empty string")
        if self.evidence_class in _EMPIRICAL_EVIDENCE:
            for name in ("dataset_id", "dataset_version", "record_id"):
                value = getattr(self, name)
                if not isinstance(value, str) or not value.strip():
                    raise ValueError(f"{name} is required for {self.evidence_class} evidence")
        if self.evidence_class == "derived" and not (
            isinstance(self.transformation, str) and self.transformation.strip()
        ):
            raise ValueError("derived evidence requires a documented transformation")


@dataclass(frozen=True)
class StimulusProtocol:
    """Non-overlapping baseline, early-response, and late-response windows."""

    duration_ms: float
    baseline_ms: Tuple[float, float]
    early_ms: Tuple[float, float]
    late_ms: Tuple[float, float]

    def __post_init__(self) -> None:
        if not math.isfinite(self.duration_ms) or self.duration_ms <= 0:
            raise ValueError("duration_ms must be finite and positive")
        windows = (self.baseline_ms, self.early_ms, self.late_ms)
        normalized = []
        for name, window in zip(("baseline_ms", "early_ms", "late_ms"), windows):
            if len(window) != 2:
                raise ValueError(f"{name} must contain start and end")
            start, end = window
            if not (math.isfinite(start) and math.isfinite(end)):
                raise ValueError(f"{name} bounds must be finite")
            if start < 0 or end <= start or end > self.duration_ms:
                raise ValueError(f"{name} must lie within the protocol duration")
            normalized.append((float(start), float(end)))
        ordered = sorted(normalized)
        if any(left[1] > right[0] for left, right in zip(ordered, ordered[1:])):
            raise ValueError("protocol windows must not overlap")


@dataclass(frozen=True)
class PopulationActivity:
    """Spike times in milliseconds, grouped by neuron for one population."""

    population_id: str
    polarity: str
    spikes_by_neuron_ms: Tuple[Tuple[float, ...], ...]
    protocol: StimulusProtocol

    def __post_init__(self) -> None:
        if not isinstance(self.population_id, str) or not self.population_id.strip():
            raise ValueError("population_id must be non-empty")
        if self.polarity not in {"excitatory", "inhibitory", "unknown"}:
            raise ValueError("polarity must be excitatory, inhibitory, or unknown")
        if not isinstance(self.spikes_by_neuron_ms, tuple) or not self.spikes_by_neuron_ms:
            raise ValueError("spikes_by_neuron_ms must contain at least one neuron")
        for neuron_index, train in enumerate(self.spikes_by_neuron_ms):
            if not isinstance(train, tuple):
                raise ValueError("each neuron spike train must be a tuple")
            previous = -math.inf
            for spike in train:
                if isinstance(spike, bool) or not isinstance(spike, (int, float)):
                    raise ValueError(f"spike time for neuron {neuron_index} must be numeric")
                if not math.isfinite(float(spike)) or spike < 0 or spike > self.protocol.duration_ms:
                    raise ValueError(f"spike time for neuron {neuron_index} is outside protocol")
                if spike < previous:
                    raise ValueError(f"spike times for neuron {neuron_index} must be sorted")
                previous = float(spike)


@dataclass(frozen=True)
class MetricReference:
    """Target value and absolute tolerance for one explicitly named metric."""

    value: float
    tolerance: float
    unit: str

    def __post_init__(self) -> None:
        if not math.isfinite(self.value):
            raise ValueError("reference value must be finite")
        if not math.isfinite(self.tolerance) or self.tolerance <= 0:
            raise ValueError("reference tolerance must be finite and positive")
        if not isinstance(self.unit, str) or not self.unit.strip():
            raise ValueError("reference unit must be non-empty")


@dataclass(frozen=True)
class PhysiologyReference:
    """Reference metrics tied to one population and provenance record."""

    population_id: str
    cell_class: str
    provenance: EvidenceProvenance
    metrics: Mapping[str, MetricReference]

    def __post_init__(self) -> None:
        for name in ("population_id", "cell_class"):
            value = getattr(self, name)
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"{name} must be non-empty")
        allowed = {
            "baseline_firing_rate_hz", "early_firing_rate_hz",
            "late_firing_rate_hz", "isi_cv", "evoked_gain_hz",
            "adaptation_index",
        }
        normalized = dict(self.metrics)
        if not normalized:
            raise ValueError("at least one reference metric is required")
        unknown = set(normalized) - allowed
        if unknown:
            raise ValueError(f"unsupported reference metrics: {sorted(unknown)}")
        if any(not isinstance(item, MetricReference) for item in normalized.values()):
            raise ValueError("metrics must contain MetricReference values")
        object.__setattr__(self, "metrics", MappingProxyType(normalized))


def _window_rate(spikes: Tuple[Tuple[float, ...], ...], window: Tuple[float, float]) -> float:
    start, end = window
    count = sum(1 for train in spikes for spike in train if start <= spike < end)
    duration_seconds = (end - start) / 1000.0
    return count / (len(spikes) * duration_seconds)


def _isi_cv(spikes: Tuple[Tuple[float, ...], ...]) -> Optional[float]:
    cvs = []
    for train in spikes:
        intervals = [
            float(right) - float(left)
            for left, right in zip(train, train[1:])
        ]
        if len(intervals) < 2:
            continue
        mean_interval = fmean(intervals)
        if mean_interval > 0:
            cvs.append(pstdev(intervals) / mean_interval)
    return fmean(cvs) if cvs else None


def summarize_population_activity(activity: PopulationActivity) -> dict[str, Optional[float]]:
    """Compute population firing and response statistics from spike times."""
    protocol = activity.protocol
    baseline = _window_rate(activity.spikes_by_neuron_ms, protocol.baseline_ms)
    early = _window_rate(activity.spikes_by_neuron_ms, protocol.early_ms)
    late = _window_rate(activity.spikes_by_neuron_ms, protocol.late_ms)
    gain = early - baseline
    adaptation = None if early <= 0 else (late - early) / early
    return {
        "baseline_firing_rate_hz": baseline,
        "early_firing_rate_hz": early,
        "late_firing_rate_hz": late,
        "isi_cv": _isi_cv(activity.spikes_by_neuron_ms),
        "evoked_gain_hz": gain,
        "adaptation_index": adaptation,
    }


def evaluate_population_physiology(
    activity: PopulationActivity,
    reference: PhysiologyReference,
) -> dict[str, object]:
    """Compare measured model activity with a sourced reference, metric by metric.

    Tolerance-normalized errors are descriptive only. Metrics are not collapsed
    into a single biological-fidelity score because their scales and evidence
    quality differ. Missing/undefined metrics are reported as unavailable.
    """
    if activity.population_id != reference.population_id:
        raise ValueError("activity and reference population_id must match")
    observed = summarize_population_activity(activity)
    comparisons = {}
    available = 0
    passed = 0
    for name, target in reference.metrics.items():
        actual = observed.get(name)
        if actual is None:
            comparisons[name] = {
                "available": False,
                "observed": None,
                "reference": target.value,
                "tolerance": target.tolerance,
                "unit": target.unit,
            }
            continue
        error = abs(float(actual) - target.value)
        within = error <= target.tolerance
        available += 1
        passed += int(within)
        comparisons[name] = {
            "available": True,
            "observed": float(actual),
            "reference": target.value,
            "absolute_error": error,
            "tolerance": target.tolerance,
            "normalized_error": error / target.tolerance,
            "within_tolerance": within,
            "unit": target.unit,
        }

    evidence_class = reference.provenance.evidence_class
    return {
        "schema_version": "1.0",
        "evaluation_type": "population_physiology_comparison",
        "population_id": activity.population_id,
        "cell_class": reference.cell_class,
        "polarity": activity.polarity,
        "observed_metrics": observed,
        "comparisons": comparisons,
        "coverage": {
            "requested_metric_count": len(reference.metrics),
            "available_metric_count": available,
            "unavailable_metric_count": len(reference.metrics) - available,
            "within_tolerance_count": passed,
        },
        "evidence": {
            "evidence_class": evidence_class,
            "description": reference.provenance.description,
            "species": reference.provenance.species,
            "dataset_id": reference.provenance.dataset_id,
            "dataset_version": reference.provenance.dataset_version,
            "record_id": reference.provenance.record_id,
            "protocol": reference.provenance.protocol,
            "transformation": reference.provenance.transformation,
            "eligible_as_empirical_validation": evidence_class in _EMPIRICAL_EVIDENCE,
        },
        "interpretation": {
            "biological_fidelity_score": None,
            "reason": (
                "No aggregate biological-fidelity score is emitted; inspect "
                "per-metric errors, coverage, and evidence provenance."
            ),
            "limitations": [
                "population summaries do not capture spatial or single-cell heterogeneity fully",
                "ISI CV is unavailable when too few intervals are observed",
                "reference tolerances must be justified by dataset and protocol",
                "population priors are not cell-matched empirical validation",
                "synthetic and model-assumption references are not biological evidence",
                "passing these metrics does not establish a biologically complete neuron or circuit",
            ],
        },
    }


__all__ = [
    "EvidenceProvenance",
    "StimulusProtocol",
    "PopulationActivity",
    "MetricReference",
    "PhysiologyReference",
    "summarize_population_activity",
    "evaluate_population_physiology",
]
