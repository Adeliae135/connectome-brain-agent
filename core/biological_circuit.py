"""Backend-neutral, evidence-traceable anatomical circuit schema."""
from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
import hashlib
import json
import math
from typing import Any

BIOLOGICAL_CIRCUIT_SCHEMA_VERSION = 1


class Species(str, Enum):
    MOUSE = "mouse"
    HUMAN = "human"
    RAT = "rat"
    NONHUMAN_PRIMATE = "nonhuman_primate"
    UNKNOWN = "unknown"


class CorticalLayer(str, Enum):
    L1 = "L1"
    L2_3 = "L2/3"
    L4 = "L4"
    L5 = "L5"
    L6 = "L6"


class CellPolarity(str, Enum):
    EXCITATORY = "excitatory"
    INHIBITORY = "inhibitory"
    UNKNOWN = "unknown"


class EvidenceClass(str, Enum):
    MEASURED = "measured"
    DERIVED = "derived"
    POPULATION_PRIOR = "population_prior"
    MODEL_ASSUMPTION = "model_assumption"
    UNKNOWN = "unknown"


class BiologicalCircuitError(ValueError):
    """Raised when an anatomical circuit specification is inconsistent."""


def _required(value: str | None, name: str, optional: bool = False) -> None:
    if optional and value is None:
        return
    if not isinstance(value, str) or not value.strip():
        raise BiologicalCircuitError(f"{name} must be a non-empty string")


def _nonnegative(value: float | None, name: str) -> None:
    if value is None:
        return
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise BiologicalCircuitError(f"{name} must be numeric")
    if not math.isfinite(float(value)) or value < 0:
        raise BiologicalCircuitError(f"{name} must be finite and non-negative")


@dataclass(frozen=True)
class BrainRegion:
    region_id: str
    species: Species
    name: str
    parent_region_id: str | None = None
    region_type: str = "unspecified"

    def __post_init__(self) -> None:
        _required(self.region_id, "region_id")
        _required(self.name, "region name")
        _required(self.region_type, "region_type")
        _required(self.parent_region_id, "parent_region_id", True)
        if not isinstance(self.species, Species):
            raise BiologicalCircuitError("species must be a Species value")


@dataclass(frozen=True)
class ConnectionEvidence:
    evidence_class: EvidenceClass
    species: Species
    description: str
    dataset_id: str | None = None
    dataset_version: str | None = None
    record_id: str | None = None
    transformation: str | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.evidence_class, EvidenceClass):
            raise BiologicalCircuitError("evidence_class must be an EvidenceClass value")
        if not isinstance(self.species, Species):
            raise BiologicalCircuitError("evidence species must be a Species value")
        _required(self.description, "evidence description")
        for name in ("dataset_id", "dataset_version", "record_id", "transformation"):
            _required(getattr(self, name), name, True)
        if self.evidence_class in (EvidenceClass.MEASURED, EvidenceClass.DERIVED):
            for name in ("dataset_id", "dataset_version", "record_id"):
                _required(getattr(self, name), name)
        if self.evidence_class == EvidenceClass.DERIVED:
            _required(self.transformation, "transformation")


@dataclass(frozen=True)
class CellPopulation:
    population_id: str
    species: Species
    brain_region_id: str
    cell_class: str
    polarity: CellPolarity = CellPolarity.UNKNOWN
    cortical_area: str | None = None
    cortical_layer: CorticalLayer | None = None
    subtype: str | None = None
    projection_class: str | None = None
    morphology_model: str | None = None
    evidence: tuple[ConnectionEvidence, ...] = ()

    def __post_init__(self) -> None:
        for name in ("population_id", "brain_region_id", "cell_class"):
            _required(getattr(self, name), name)
        if not isinstance(self.species, Species):
            raise BiologicalCircuitError("population species must be a Species value")
        if not isinstance(self.polarity, CellPolarity):
            raise BiologicalCircuitError("polarity must be a CellPolarity value")
        if self.cortical_layer is not None and not isinstance(self.cortical_layer, CorticalLayer):
            raise BiologicalCircuitError("cortical_layer must be a CorticalLayer value")
        for name in ("cortical_area", "subtype", "projection_class", "morphology_model"):
            _required(getattr(self, name), name, True)
        if not isinstance(self.evidence, tuple) or any(
            not isinstance(item, ConnectionEvidence) for item in self.evidence
        ):
            raise BiologicalCircuitError("evidence must be a tuple of ConnectionEvidence")


@dataclass(frozen=True)
class CircuitConnection:
    connection_id: str
    pre_population_id: str
    post_population_id: str
    evidence: tuple[ConnectionEvidence, ...]
    synapse_count: int | None = None
    connection_probability: float | None = None
    weight_nS: float | None = None
    delay_ms: float | None = None
    synapse_class: str | None = None
    receptor_class: str | None = None

    def __post_init__(self) -> None:
        for name in ("connection_id", "pre_population_id", "post_population_id"):
            _required(getattr(self, name), name)
        if not isinstance(self.evidence, tuple) or not self.evidence or any(
            not isinstance(item, ConnectionEvidence) for item in self.evidence
        ):
            raise BiologicalCircuitError("connection evidence must be a non-empty tuple")
        if self.synapse_count is not None and (
            isinstance(self.synapse_count, bool)
            or not isinstance(self.synapse_count, int)
            or self.synapse_count < 0
        ):
            raise BiologicalCircuitError("synapse_count must be a non-negative integer")
        if self.connection_probability is not None:
            p = self.connection_probability
            if isinstance(p, bool) or not isinstance(p, (int, float)) or not math.isfinite(float(p)) or not 0 <= p <= 1:
                raise BiologicalCircuitError("connection_probability must be between 0 and 1")
        _nonnegative(self.weight_nS, "weight_nS")
        _nonnegative(self.delay_ms, "delay_ms")
        _required(self.synapse_class, "synapse_class", True)
        _required(self.receptor_class, "receptor_class", True)


def _evidence_dict(item: ConnectionEvidence) -> dict[str, Any]:
    return {
        "evidence_class": item.evidence_class.value,
        "species": item.species.value,
        "description": item.description,
        "dataset_id": item.dataset_id,
        "dataset_version": item.dataset_version,
        "record_id": item.record_id,
        "transformation": item.transformation,
    }


@dataclass(frozen=True)
class BiologicalCircuitSpec:
    circuit_id: str
    species: Species
    regions: tuple[BrainRegion, ...]
    populations: tuple[CellPopulation, ...]
    connections: tuple[CircuitConnection, ...]
    schema_version: int = BIOLOGICAL_CIRCUIT_SCHEMA_VERSION
    dataset_manifest: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        _required(self.circuit_id, "circuit_id")
        if not isinstance(self.species, Species):
            raise BiologicalCircuitError("circuit species must be a Species value")
        if self.schema_version != BIOLOGICAL_CIRCUIT_SCHEMA_VERSION:
            raise BiologicalCircuitError(f"unsupported circuit schema version: {self.schema_version}")
        for name in ("regions", "populations", "connections", "dataset_manifest"):
            if not isinstance(getattr(self, name), tuple):
                raise BiologicalCircuitError(f"{name} must be a tuple")
        if any(not isinstance(x, BrainRegion) for x in self.regions):
            raise BiologicalCircuitError("regions contains an invalid record")
        if any(not isinstance(x, CellPopulation) for x in self.populations):
            raise BiologicalCircuitError("populations contains an invalid record")
        if any(not isinstance(x, CircuitConnection) for x in self.connections):
            raise BiologicalCircuitError("connections contains an invalid record")
        if any(not isinstance(x, str) or not x.strip() for x in self.dataset_manifest):
            raise BiologicalCircuitError("dataset_manifest entries must be non-empty strings")

        regions = self._index(self.regions, "region_id", "region")
        populations = self._index(self.populations, "population_id", "population")
        self._index(self.connections, "connection_id", "connection")

        for region in self.regions:
            if region.species != self.species:
                raise BiologicalCircuitError("region species does not match circuit species")
            if region.parent_region_id is not None:
                parent = regions.get(region.parent_region_id)
                if parent is None:
                    raise BiologicalCircuitError("region parent does not exist")
                if parent.species != region.species:
                    raise BiologicalCircuitError("parent region species mismatch")

        for population in self.populations:
            if population.species != self.species:
                raise BiologicalCircuitError("population species does not match circuit species")
            if population.brain_region_id not in regions:
                raise BiologicalCircuitError("population references an unknown brain region")
            for evidence in population.evidence:
                if evidence.species not in (self.species, Species.UNKNOWN):
                    raise BiologicalCircuitError("population evidence species mismatch")

        for connection in self.connections:
            pre = populations.get(connection.pre_population_id)
            post = populations.get(connection.post_population_id)
            if pre is None or post is None:
                raise BiologicalCircuitError("connection endpoint references an unknown population")
            if pre.species != post.species or pre.species != self.species:
                raise BiologicalCircuitError("connection cannot cross species")
            for evidence in connection.evidence:
                if evidence.species not in (self.species, Species.UNKNOWN):
                    raise BiologicalCircuitError("connection evidence species mismatch")

    @staticmethod
    def _index(items: tuple[Any, ...], field: str, label: str) -> dict[str, Any]:
        result: dict[str, Any] = {}
        for item in items:
            key = getattr(item, field)
            if key in result:
                raise BiologicalCircuitError(f"duplicate {label} id: {key}")
            result[key] = item
        return result

    def to_dict(self) -> dict[str, Any]:
        """Return stable JSON-compatible data; list order is canonicalized by ID."""
        return {
            "schema_version": self.schema_version,
            "circuit_id": self.circuit_id,
            "species": self.species.value,
            "dataset_manifest": sorted(self.dataset_manifest),
            "regions": [{
                "region_id": x.region_id, "species": x.species.value, "name": x.name,
                "parent_region_id": x.parent_region_id, "region_type": x.region_type,
            } for x in sorted(self.regions, key=lambda x: x.region_id)],
            "populations": [{
                "population_id": x.population_id, "species": x.species.value,
                "brain_region_id": x.brain_region_id, "cell_class": x.cell_class,
                "polarity": x.polarity.value, "cortical_area": x.cortical_area,
                "cortical_layer": x.cortical_layer.value if x.cortical_layer else None,
                "subtype": x.subtype, "projection_class": x.projection_class,
                "morphology_model": x.morphology_model,
                "evidence": [_evidence_dict(e) for e in x.evidence],
            } for x in sorted(self.populations, key=lambda x: x.population_id)],
            "connections": [{
                "connection_id": x.connection_id, "pre_population_id": x.pre_population_id,
                "post_population_id": x.post_population_id, "synapse_count": x.synapse_count,
                "connection_probability": x.connection_probability, "weight_nS": x.weight_nS,
                "delay_ms": x.delay_ms, "synapse_class": x.synapse_class,
                "receptor_class": x.receptor_class,
                "evidence": [_evidence_dict(e) for e in x.evidence],
            } for x in sorted(self.connections, key=lambda x: x.connection_id)],
        }

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), ensure_ascii=False, sort_keys=True,
                          separators=(",", ":"), allow_nan=False)

    @property
    def fingerprint(self) -> str:
        return hashlib.sha256(self.to_json().encode("utf-8")).hexdigest()
