"""Bind a sampled biological specification to an explicit AdEx reference.

The topology remains sampled from population-level probabilities. Cell
identities and electrical parameters are caller-supplied engineering
assignments, never inferred from anatomy or promoted from fitted candidates.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from fractions import Fraction
import hashlib
import json
import math
from typing import Mapping

import torch

from core.adaptive_dynamics import AdExParameters, ConductanceSynapseParameters
from core.anatomy.biological_circuit import BiologicalCircuitSpec, ConnectionEvidence, EvidenceClass, Species
from core.anatomy.biological_circuit_compiler import (
    CompiledBiologicalCircuit, DEFAULT_MAX_CANDIDATE_PAIRS, compile_biological_circuit,
)
from core.heterogeneous_adex import HeterogeneousAdExConfiguration
from core.heterogeneous_adex_circuit import HeterogeneousCircuitConfiguration


@dataclass(frozen=True)
class AdExCellAssignment:
    neuron_id: str
    parameters: AdExParameters
    parameter_evidence: ConnectionEvidence

    def __post_init__(self):
        if not isinstance(self.neuron_id, str) or not self.neuron_id.strip():
            raise ValueError("neuron_id must be nonempty")
        if not isinstance(self.parameters, AdExParameters):
            raise TypeError("each cell requires explicit AdExParameters")
        if not isinstance(self.parameter_evidence, ConnectionEvidence):
            raise TypeError("each cell requires parameter evidence")
        if self.parameter_evidence.evidence_class is not EvidenceClass.MODEL_ASSUMPTION:
            raise ValueError("only explicit engineering parameter assumptions are supported")


@dataclass(frozen=True)
class CompiledAdExCircuit:
    compiled: CompiledBiologicalCircuit
    runtime: HeterogeneousCircuitConfiguration
    parameter_evidence: tuple[ConnectionEvidence, ...]

    @property
    def node_identity_kind(self) -> str:
        return "caller_assigned_engineering_id"


def _delay_steps(delay_ms: float, dt_ms: float) -> int:
    # Interpret the originally declared decimal values, not tensor-rounded
    # compiler output. Off-grid or zero delays must be explicitly resolved
    # by a future policy; this adapter never silently rounds or changes them.
    if not math.isfinite(delay_ms) or delay_ms <= 0:
        raise ValueError("AdEx adapter requires positive declared delays")
    ratio = Fraction(str(delay_ms)) / Fraction(str(dt_ms))
    if ratio.denominator != 1:
        raise ValueError("declared delay must be an exact integer multiple of dt_ms")
    return ratio.numerator


def compile_biological_adex(
    spec: BiologicalCircuitSpec, *,
    assignments: Mapping[str, tuple[AdExCellAssignment, ...]],
    random_seed: int, dt_ms: float, substeps: int = 4,
    conductance: ConductanceSynapseParameters = ConductanceSynapseParameters(),
    device: torch.device | str = "cpu", dtype: torch.dtype = torch.float32,
    max_candidate_pairs: int = DEFAULT_MAX_CANDIDATE_PAIRS,
) -> CompiledAdExCircuit:
    """Compile internally and bind each generated graph column to a caller ID.

    Every referenced population needs its ordered, nonempty cell assignments.
    Unreferenced populations are rejected rather than silently dropped.
    Source specification, sampling seed, ordered binding and parameter
    assumptions are part of the runtime checkpoint compatibility fingerprint.
    """
    if not isinstance(spec, BiologicalCircuitSpec):
        raise TypeError("expected BiologicalCircuitSpec")
    if isinstance(dt_ms, bool) or not isinstance(dt_ms, (int, float)) or not math.isfinite(dt_ms) or dt_ms <= 0:
        raise ValueError("dt_ms must be finite and positive")
    if dtype not in (torch.float32, torch.float64):
        raise TypeError("AdEx reference requires float32 or float64")
    participants = {p for edge in spec.connections for p in (edge.pre_population_id, edge.post_population_id)}
    if not participants or set(assignments) != participants:
        raise ValueError("assignments must cover exactly every referenced population")
    ordered = []
    sizes = {}
    cells = []
    for population in sorted(participants):
        records = assignments[population]
        if not isinstance(records, tuple) or not records or any(not isinstance(c, AdExCellAssignment) for c in records):
            raise ValueError("each population requires a nonempty ordered tuple of assignments")
        if any(c.parameter_evidence.species not in (spec.species, Species.UNKNOWN) for c in records):
            raise ValueError("parameter evidence species does not match circuit")
        sizes[population] = len(records)
        cells.extend(records)
        ordered.append({"population_id": population, "cells": [asdict(c) for c in records]})

    neuron_config = HeterogeneousAdExConfiguration(
        tuple(c.neuron_id for c in cells), tuple(c.parameters for c in cells),
    )
    neuron_config.fingerprint(dt_ms=dt_ms, substeps=substeps)
    if not isinstance(conductance, ConductanceSynapseParameters):
        raise TypeError("expected ConductanceSynapseParameters")
    delay_by_connection = {}
    for edge in spec.connections:
        if edge.delay_ms is None:
            raise ValueError("every connection requires an explicit delay_ms")
        delay_by_connection[edge.connection_id] = _delay_steps(edge.delay_ms, dt_ms)

    compiled = compile_biological_circuit(
        spec, population_sizes=sizes, random_seed=random_seed, device=device,
        dtype=dtype, max_candidate_pairs=max_candidate_pairs,
    )
    # The compiler owns the exact graph edge order. Its declared float tensor
    # must preserve a positive delay in the target precision; we use the source
    # specification's exact integer conversion rather than reverse rounding.
    if torch.any(compiled.edge_delays_ms <= 0):
        raise ValueError("declared delay not positive in graph dtype")
    delay_steps = tuple(delay_by_connection[c] for c in compiled.edge_connection_ids)
    expected_offsets = []
    start = 0
    for population in sorted(participants):
        stop = start + sizes[population]
        expected_offsets.append((population, start, stop))
        start = stop
    if compiled.population_offsets != tuple(expected_offsets) or compiled.source_fingerprint != spec.fingerprint:
        raise ValueError("compiler binding or source fingerprint mismatch")

    payload = {
        "schema": "sampled-biological-adex-v1",
        "source_fingerprint": spec.fingerprint,
        "topology_kind": compiled.topology_kind,
        "seed": random_seed,
        "delay_policy": "positive-exact-decimal-integration-steps",
        "ordered_assignments": ordered,
    }
    provenance = hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(",", ":"),
                                           allow_nan=False).encode()).hexdigest()
    runtime = HeterogeneousCircuitConfiguration(
        neuron_config, compiled.connectivity, delay_steps, dt_ms, substeps, conductance,
        provenance_fingerprint=provenance,
    )
    return CompiledAdExCircuit(compiled, runtime, tuple(c.parameter_evidence for c in cells))
