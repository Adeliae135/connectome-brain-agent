"""Evidence-traceable cortical laminar projection rules.

Rules describe population-level constraints. They do not assert that a
particular individual synapse was observed. Numerical values must be supplied
by a dataset, a declared population prior, or an explicitly labelled model
assumption.
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import math

from core.anatomy.biological_circuit import (
    BiologicalCircuitError,
    BiologicalCircuitSpec,
    CellPopulation,
    CircuitConnection,
    ConnectionEvidence,
    CorticalLayer,
    EvidenceClass,
    Species,
)


class LaminarRuleError(ValueError):
    """Raised for invalid or incompatible laminar projection rules."""


@dataclass(frozen=True)
class LaminarProjectionRule:
    rule_id: str
    species: Species
    source_layer: CorticalLayer
    target_layer: CorticalLayer
    connection_probability: float
    weight_nS: float
    delay_ms: float
    evidence: tuple[ConnectionEvidence, ...]
    source_area: str | None = None
    target_area: str | None = None
    source_cell_class: str | None = None
    target_cell_class: str | None = None
    synapse_class: str | None = None
    receptor_class: str | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.rule_id, str) or not self.rule_id.strip():
            raise LaminarRuleError("rule_id must be a non-empty string")
        if not isinstance(self.species, Species) or self.species is Species.UNKNOWN:
            raise LaminarRuleError("rule species must be a known Species")
        if not isinstance(self.source_layer, CorticalLayer) or not isinstance(self.target_layer, CorticalLayer):
            raise LaminarRuleError("source_layer and target_layer must be CorticalLayer values")
        p = self.connection_probability
        if isinstance(p, bool) or not isinstance(p, (int, float)) or not math.isfinite(float(p)) or not 0 <= p <= 1:
            raise LaminarRuleError("connection_probability must be between 0 and 1")
        for name in ("weight_nS", "delay_ms"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(float(value)) or value < 0:
                raise LaminarRuleError(f"{name} must be finite and non-negative")
        for name in ("source_area", "target_area", "source_cell_class",
                     "target_cell_class", "synapse_class", "receptor_class"):
            value = getattr(self, name)
            if value is not None and (not isinstance(value, str) or not value.strip()):
                raise LaminarRuleError(f"{name} must be None or a non-empty string")
        if not isinstance(self.evidence, tuple) or not self.evidence:
            raise LaminarRuleError("evidence must be a non-empty tuple")
        if any(not isinstance(item, ConnectionEvidence) for item in self.evidence):
            raise LaminarRuleError("evidence contains an invalid record")
        for item in self.evidence:
            if item.species not in (self.species, Species.UNKNOWN):
                raise LaminarRuleError("evidence species does not match rule species")


@dataclass(frozen=True)
class LaminarProjectionRuleSet:
    rule_set_id: str
    species: Species
    rules: tuple[LaminarProjectionRule, ...]

    def __post_init__(self) -> None:
        if not isinstance(self.rule_set_id, str) or not self.rule_set_id.strip():
            raise LaminarRuleError("rule_set_id must be a non-empty string")
        if not isinstance(self.species, Species) or self.species is Species.UNKNOWN:
            raise LaminarRuleError("rule set species must be known")
        if not isinstance(self.rules, tuple):
            raise LaminarRuleError("rules must be a tuple")
        seen: set[str] = set()
        for rule in self.rules:
            if not isinstance(rule, LaminarProjectionRule):
                raise LaminarRuleError("rules contains an invalid record")
            if rule.rule_id in seen:
                raise LaminarRuleError(f"duplicate rule_id: {rule.rule_id}")
            seen.add(rule.rule_id)
            if rule.species != self.species:
                raise LaminarRuleError("rule species does not match rule set species")

    @property
    def fingerprint(self) -> str:
        records = []
        for rule in sorted(self.rules, key=lambda item: item.rule_id):
            records.append({
                "rule_id": rule.rule_id,
                "species": rule.species.value,
                "source_layer": rule.source_layer.value,
                "target_layer": rule.target_layer.value,
                "connection_probability": rule.connection_probability,
                "weight_nS": rule.weight_nS,
                "delay_ms": rule.delay_ms,
                "source_area": rule.source_area,
                "target_area": rule.target_area,
                "source_cell_class": rule.source_cell_class,
                "target_cell_class": rule.target_cell_class,
                "synapse_class": rule.synapse_class,
                "receptor_class": rule.receptor_class,
                "evidence": [{
                    "evidence_class": item.evidence_class.value,
                    "species": item.species.value,
                    "description": item.description,
                    "dataset_id": item.dataset_id,
                    "dataset_version": item.dataset_version,
                    "record_id": item.record_id,
                    "transformation": item.transformation,
                } for item in rule.evidence],
            })
        payload = json.dumps({
            "rule_set_id": self.rule_set_id,
            "species": self.species.value,
            "rules": records,
        }, sort_keys=True, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _matches(population: CellPopulation, *, layer: CorticalLayer,
             area: str | None, cell_class: str | None) -> bool:
    return (
        population.cortical_layer is layer
        and (area is None or population.cortical_area == area)
        and (cell_class is None or population.cell_class == cell_class)
    )


def expand_laminar_projection_rules(
    spec: BiologicalCircuitSpec,
    rule_set: LaminarProjectionRuleSet,
    *,
    require_match: bool = True,
) -> BiologicalCircuitSpec:
    """Expand each layer rule over matching source/target populations.

    A rule with an unspecified area or cell class applies to every matching
    population in that layer. This broad matching is explicit and can create
    multiple population-level edges. It does not invent neuron-level anatomy.
    """
    if not isinstance(spec, BiologicalCircuitSpec):
        raise TypeError("spec must be a BiologicalCircuitSpec")
    if not isinstance(rule_set, LaminarProjectionRuleSet):
        raise TypeError("rule_set must be a LaminarProjectionRuleSet")
    if spec.species != rule_set.species:
        raise LaminarRuleError("rule set species does not match circuit species")

    existing = {edge.connection_id for edge in spec.connections}
    generated: list[CircuitConnection] = []
    for rule in sorted(rule_set.rules, key=lambda item: item.rule_id):
        sources = [
            p for p in spec.populations
            if p.species == rule.species
            and _matches(p, layer=rule.source_layer, area=rule.source_area,
                         cell_class=rule.source_cell_class)
        ]
        targets = [
            p for p in spec.populations
            if p.species == rule.species
            and _matches(p, layer=rule.target_layer, area=rule.target_area,
                         cell_class=rule.target_cell_class)
        ]
        matches = 0
        for pre in sorted(sources, key=lambda item: item.population_id):
            for post in sorted(targets, key=lambda item: item.population_id):
                connection_id = f"{rule.rule_id}:{pre.population_id}->{post.population_id}"
                if connection_id in existing:
                    raise LaminarRuleError(f"generated connection ID already exists: {connection_id}")
                existing.add(connection_id)
                generated.append(CircuitConnection(
                    connection_id=connection_id,
                    pre_population_id=pre.population_id,
                    post_population_id=post.population_id,
                    evidence=rule.evidence,
                    connection_probability=rule.connection_probability,
                    weight_nS=rule.weight_nS,
                    delay_ms=rule.delay_ms,
                    synapse_class=rule.synapse_class,
                    receptor_class=rule.receptor_class,
                ))
                matches += 1
        if require_match and matches == 0:
            raise LaminarRuleError(f"rule {rule.rule_id} matched no source/target populations")

    dataset_ids = {
        item.dataset_id
        for rule in rule_set.rules
        for item in rule.evidence
        if item.dataset_id is not None
    }
    manifest = tuple(sorted(set(spec.dataset_manifest).union(dataset_ids)))
    return BiologicalCircuitSpec(
        circuit_id=spec.circuit_id,
        species=spec.species,
        regions=spec.regions,
        populations=spec.populations,
        connections=spec.connections + tuple(generated),
        schema_version=spec.schema_version,
        dataset_manifest=manifest,
    )
