"""Bounded, reproducible parameter-space mutation for biological model variants.

Bounds are explicit engineering priors unless a spec cites a versioned empirical
source. This module proposes parameter variants only; it does not alter live
models, train candidates, or claim that a bounded value is biologically valid.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
import random
from types import MappingProxyType
from typing import Callable, Mapping, Optional, Tuple


_ALLOWED_EVIDENCE = {"empirical", "engineering_prior", "derived"}


@dataclass(frozen=True)
class ParameterSpec:
    """One evolvable scalar with units, provenance, and a hard admissible range."""

    name: str
    unit: str
    lower: Optional[float]
    upper: Optional[float]
    mutation_sigma: float
    evidence_class: str
    evidence_source: str

    def __post_init__(self) -> None:
        if not self.name.strip():
            raise ValueError("parameter name must not be empty")
        if not self.unit.strip():
            raise ValueError("parameter unit must not be empty")
        if self.lower is not None and not math.isfinite(self.lower):
            raise ValueError("parameter lower bound must be finite when provided")
        if self.upper is not None and not math.isfinite(self.upper):
            raise ValueError("parameter upper bound must be finite when provided")
        if self.lower is not None and self.upper is not None and self.lower >= self.upper:
            raise ValueError("parameter lower bound must be below upper bound")
        if not math.isfinite(self.mutation_sigma) or self.mutation_sigma <= 0:
            raise ValueError("mutation_sigma must be finite and positive")
        if self.evidence_class not in _ALLOWED_EVIDENCE:
            raise ValueError(f"evidence_class must be one of {sorted(_ALLOWED_EVIDENCE)}")
        if not self.evidence_source.strip():
            raise ValueError("evidence_source must identify provenance")


@dataclass(frozen=True)
class ParameterGenome:
    """Immutable named parameter vector with deterministic provenance."""

    values: Mapping[str, float]
    schema_id: str
    generation: int = 0
    parent_id: Optional[str] = None
    candidate_id: Optional[str] = None

    def __post_init__(self) -> None:
        if not self.schema_id.strip():
            raise ValueError("schema_id must not be empty")
        if self.generation < 0:
            raise ValueError("generation must be non-negative")
        normalized = {}
        for name, value in self.values.items():
            if not isinstance(name, str) or not name.strip():
                raise ValueError("parameter names must be non-empty strings")
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise ValueError(f"{name} must be numeric")
            value = float(value)
            if not math.isfinite(value):
                raise ValueError(f"{name} must be finite")
            normalized[name] = value
        object.__setattr__(self, "values", MappingProxyType(normalized))


@dataclass(frozen=True)
class MutationRecord:
    """Audit record for one proposed child; no hidden model mutation occurs."""

    genome: ParameterGenome
    seed: int
    mutated_parameters: Tuple[str, ...]
    unchanged_parameters: Tuple[str, ...]


def validate_genome(genome: ParameterGenome, specs: Tuple[ParameterSpec, ...]) -> None:
    """Require an exact schema match and enforce all declared hard bounds."""
    by_name = {spec.name: spec for spec in specs}
    if len(by_name) != len(specs):
        raise ValueError("parameter specs contain duplicate names")
    if set(genome.values) != set(by_name):
        missing = sorted(set(by_name) - set(genome.values))
        extra = sorted(set(genome.values) - set(by_name))
        raise ValueError(f"genome schema mismatch; missing={missing}, extra={extra}")
    for name, value in genome.values.items():
        spec = by_name[name]
        below_lower = spec.lower is not None and value < spec.lower
        above_upper = spec.upper is not None and value > spec.upper
        if below_lower or above_upper:
            raise ValueError(
                f"{name}={value} is outside [{spec.lower}, {spec.upper}] {spec.unit}"
            )


def _reflect_into_bounds(value: float, lower: float, upper: float) -> float:
    """Reflect a proposal at boundaries instead of clipping probability mass."""
    width = upper - lower
    offset = (value - lower) % (2.0 * width)
    if offset > width:
        offset = 2.0 * width - offset
    return lower + offset


def mutate_genome(
    parent: ParameterGenome,
    specs: Tuple[ParameterSpec, ...],
    *,
    seed: int,
    mutation_rate: float = 0.25,
    sigma_scale: float = 1.0,
    candidate_id: Optional[str] = None,
    validate_candidate: Optional[Callable[[ParameterGenome], None]] = None,
) -> MutationRecord:
    """Create a seeded Gaussian-mutation child while preserving hard bounds.

    Mutation standard deviation is spec.mutation_sigma * sigma_scale. A
    parameter is selected independently with mutation_rate. Boundary
    reflection avoids silently clipping every out-of-range proposal to an edge.
    """
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise ValueError("seed must be an integer")
    if not math.isfinite(mutation_rate) or not 0.0 <= mutation_rate <= 1.0:
        raise ValueError("mutation_rate must be within [0, 1]")
    if not math.isfinite(sigma_scale) or sigma_scale <= 0:
        raise ValueError("sigma_scale must be finite and positive")
    validate_genome(parent, specs)

    rng = random.Random(seed)
    values = dict(parent.values)
    mutated = []
    unchanged = []
    for spec in specs:
        if rng.random() < mutation_rate:
            proposal = values[spec.name] + rng.gauss(
                0.0, spec.mutation_sigma * sigma_scale
            )
            if spec.lower is not None and spec.upper is not None:
                proposal = _reflect_into_bounds(proposal, spec.lower, spec.upper)
            elif spec.lower is not None:
                proposal = spec.lower + abs(proposal - spec.lower)
            elif spec.upper is not None:
                proposal = spec.upper - abs(proposal - spec.upper)
            values[spec.name] = proposal
            mutated.append(spec.name)
        else:
            unchanged.append(spec.name)

    child = ParameterGenome(
        values=values,
        schema_id=parent.schema_id,
        generation=parent.generation + 1,
        parent_id=parent.candidate_id,
        candidate_id=candidate_id,
    )
    validate_genome(child, specs)
    if validate_candidate is not None:
        validate_candidate(child)
    return MutationRecord(
        genome=child,
        seed=seed,
        mutated_parameters=tuple(mutated),
        unchanged_parameters=tuple(unchanged),
    )


# Initial AdEx / conductance-synapse search space. These are deliberately
# labeled engineering priors, not universal biological reference intervals.
ADAPTIVE_NEURAL_PARAMETER_SPECS: Tuple[ParameterSpec, ...] = (
    ParameterSpec("capacitance_pF", "pF", 50.0, 500.0, 10.0, "engineering_prior", "initial software search prior; requires cell-type calibration"),
    ParameterSpec("leak_conductance_nS", "nS", 1.0, 40.0, 1.0, "engineering_prior", "initial software search prior; requires cell-type calibration"),
    ParameterSpec("slope_factor_mV", "mV", 0.5, 5.0, 0.1, "engineering_prior", "initial software search prior; requires cell-type calibration"),
    ParameterSpec("exponential_threshold_mV", "mV", -60.0, -35.0, 0.5, "engineering_prior", "initial software search prior; requires cell-type calibration"),
    ParameterSpec("spike_cutoff_mV", "mV", -10.0, 30.0, 1.0, "engineering_prior", "initial software search prior; requires cell-type calibration"),
    ParameterSpec("reset_potential_mV", "mV", -80.0, -45.0, 0.5, "engineering_prior", "initial software search prior; requires cell-type calibration"),
    ParameterSpec("adaptation_coupling_nS", "nS", 0.0, 10.0, 0.25, "engineering_prior", "initial software search prior; requires cell-type calibration"),
    ParameterSpec("adaptation_time_constant_ms", "ms", 10.0, 1000.0, 10.0, "engineering_prior", "initial software search prior; requires cell-type calibration"),
    ParameterSpec("spike_adaptation_pA", "pA", 0.0, 200.0, 2.0, "engineering_prior", "initial software search prior; requires cell-type calibration"),
    ParameterSpec("excitatory_decay_ms", "ms", 0.5, 30.0, 0.25, "engineering_prior", "initial software search prior; requires receptor/cell-type calibration"),
    ParameterSpec("inhibitory_decay_ms", "ms", 0.5, 50.0, 0.25, "engineering_prior", "initial software search prior; requires receptor/cell-type calibration"),
)


def validate_adex_synapse_invariants(genome: ParameterGenome) -> None:
    """Validate cross-parameter constraints required by the current AdEx model."""
    required = {spec.name for spec in ADAPTIVE_NEURAL_PARAMETER_SPECS}
    if set(genome.values) != required:
        raise ValueError("genome does not match the AdEx/synapse parameter schema")
    values = genome.values
    if values["spike_cutoff_mV"] <= values["reset_potential_mV"]:
        raise ValueError("spike cutoff must exceed reset potential")
    if values["exponential_threshold_mV"] >= values["spike_cutoff_mV"]:
        raise ValueError("exponential threshold must be below spike cutoff")


__all__ = [
    "ParameterSpec",
    "ParameterGenome",
    "MutationRecord",
    "ADAPTIVE_NEURAL_PARAMETER_SPECS",
    "validate_genome",
    "mutate_genome",
    "validate_adex_synapse_invariants",
]
