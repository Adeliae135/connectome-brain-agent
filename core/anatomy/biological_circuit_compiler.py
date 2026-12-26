"""Compile explicit biological population connectivity into sparse runtime edges.

Sampling is an engineering realization of population-level probability, not
an empirical reconstruction of individual synapses. Evidence is retained per
generated edge so downstream experiments can audit that distinction.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping

import torch

from core.anatomy.biological_circuit import BiologicalCircuitSpec, CellPolarity
from core.sparse_connectivity import SparseConnectivity


DEFAULT_MAX_CANDIDATE_PAIRS = 5_000_000


class CircuitCompilationError(ValueError):
    """Raised when a circuit specification cannot be compiled safely."""


@dataclass(frozen=True)
class CompiledBiologicalCircuit:
    connectivity: SparseConnectivity
    edge_connection_ids: tuple[str, ...]
    edge_delays_ms: torch.Tensor
    edge_evidence: tuple[tuple[object, ...], ...]
    population_offsets: tuple[tuple[str, int, int], ...]
    source_fingerprint: str
    random_seed: int
    topology_kind: str = "sampled_from_population_probability"

    def __post_init__(self) -> None:
        count = self.connectivity.edge_count
        if len(self.edge_connection_ids) != count or len(self.edge_evidence) != count:
            raise CircuitCompilationError("per-edge provenance length mismatch")
        if self.edge_delays_ms.shape != (count,):
            raise CircuitCompilationError("edge_delays_ms must have shape [edge]")
        if self.edge_delays_ms.device != self.connectivity.device:
            raise CircuitCompilationError("edge delays and connectivity must share a device")
        if not self.edge_delays_ms.is_floating_point() or not torch.isfinite(self.edge_delays_ms).all():
            raise CircuitCompilationError("edge delays must be finite floating-point values")
        if torch.any(self.edge_delays_ms < 0):
            raise CircuitCompilationError("edge delays must be non-negative")


def compile_biological_circuit(
    spec: BiologicalCircuitSpec,
    *,
    population_sizes: Mapping[str, int],
    random_seed: int,
    device: torch.device | str = "cpu",
    dtype: torch.dtype = torch.float32,
    max_candidate_pairs: int = DEFAULT_MAX_CANDIDATE_PAIRS,
) -> CompiledBiologicalCircuit:
    """Compile a spec using independent Bernoulli sampling per ordered pair.

    Population sizes and every connection probability, conductance weight,
    delay, and presynaptic polarity must be explicit. Same-population autapses
    are excluded. This simple sampler does not enforce degree distributions,
    spatial geometry, or measured individual synapse identities.
    """
    if not isinstance(spec, BiologicalCircuitSpec):
        raise TypeError("spec must be a BiologicalCircuitSpec")
    if isinstance(random_seed, bool) or not isinstance(random_seed, int):
        raise CircuitCompilationError("random_seed must be an integer")
    if isinstance(max_candidate_pairs, bool) or not isinstance(max_candidate_pairs, int) or max_candidate_pairs < 1:
        raise CircuitCompilationError("max_candidate_pairs must be a positive integer")
    if not isinstance(dtype, torch.dtype) or not dtype.is_floating_point:
        raise CircuitCompilationError("dtype must be a floating-point torch dtype")

    populations = {p.population_id: p for p in spec.populations}
    referenced = {
        pid for edge in spec.connections
        for pid in (edge.pre_population_id, edge.post_population_id)
    }
    sizes: dict[str, int] = {}
    for pid in referenced:
        if pid not in population_sizes:
            raise CircuitCompilationError(f"missing population size: {pid}")
        size = population_sizes[pid]
        if isinstance(size, bool) or not isinstance(size, int) or size < 1:
            raise CircuitCompilationError(f"population size for {pid} must be a positive integer")
        sizes[pid] = size

    offsets: dict[str, tuple[int, int]] = {}
    cursor = 0
    for population in sorted(spec.populations, key=lambda item: item.population_id):
        size = sizes.get(population.population_id, 0)
        if size:
            offsets[population.population_id] = (cursor, cursor + size)
            cursor += size
    if cursor < 1:
        raise CircuitCompilationError("circuit has no sized populations")

    generator = torch.Generator(device="cpu")
    generator.manual_seed(random_seed)
    pre_parts, post_parts, weight_parts, inh_parts, delay_parts = [], [], [], [], []
    edge_ids: list[str] = []
    edge_evidence: list[tuple[object, ...]] = []
    candidate_total = 0

    for edge in sorted(spec.connections, key=lambda item: item.connection_id):
        for name in ("connection_probability", "weight_nS", "delay_ms"):
            if getattr(edge, name) is None:
                raise CircuitCompilationError(f"connection {edge.connection_id} has no {name}")
        pre_population = populations[edge.pre_population_id]
        if pre_population.polarity is CellPolarity.UNKNOWN:
            raise CircuitCompilationError(f"presynaptic polarity is unknown for {edge.pre_population_id}")

        pre_start, pre_stop = offsets[edge.pre_population_id]
        post_start, post_stop = offsets[edge.post_population_id]
        n_pre, n_post = pre_stop - pre_start, post_stop - post_start
        candidates = n_pre * n_post
        recurrent = edge.pre_population_id == edge.post_population_id
        if recurrent:
            candidates -= n_pre
        candidate_total += candidates
        if candidate_total > max_candidate_pairs:
            raise CircuitCompilationError("candidate pair limit exceeded")

        probability = float(edge.connection_probability)
        if candidates == 0 or probability == 0:
            continue
        sampled = torch.rand((n_pre, n_post), generator=generator) < probability
        if recurrent:
            sampled.fill_diagonal_(False)
        local_pre, local_post = torch.where(sampled)
        count = int(local_pre.numel())
        if count == 0:
            continue
        pre_parts.append(local_pre.to(torch.int64) + pre_start)
        post_parts.append(local_post.to(torch.int64) + post_start)
        weight_parts.append(torch.full((count,), float(edge.weight_nS), dtype=dtype))
        inh_parts.append(torch.full(
            (count,), pre_population.polarity is CellPolarity.INHIBITORY,
            dtype=torch.bool
        ))
        delay_parts.append(torch.full((count,), float(edge.delay_ms), dtype=dtype))
        edge_ids.extend([edge.connection_id] * count)
        edge_evidence.extend([edge.evidence] * count)

    if pre_parts:
        pre_tensor, post_tensor = torch.cat(pre_parts), torch.cat(post_parts)
        weight_tensor, inh_tensor = torch.cat(weight_parts), torch.cat(inh_parts)
        delay_tensor = torch.cat(delay_parts)
    else:
        pre_tensor = torch.empty(0, dtype=torch.int64)
        post_tensor = torch.empty(0, dtype=torch.int64)
        weight_tensor = torch.empty(0, dtype=dtype)
        inh_tensor = torch.empty(0, dtype=torch.bool)
        delay_tensor = torch.empty(0, dtype=dtype)

    target = torch.device(device)
    connectivity = SparseConnectivity(
        pre_indices=pre_tensor.to(target),
        post_indices=post_tensor.to(target),
        weights_nS=weight_tensor.to(target),
        is_inhibitory=inh_tensor.to(target),
        n_pre=cursor,
        n_post=cursor,
    )
    return CompiledBiologicalCircuit(
        connectivity=connectivity,
        edge_connection_ids=tuple(edge_ids),
        edge_delays_ms=delay_tensor.to(target),
        edge_evidence=tuple(edge_evidence),
        population_offsets=tuple((pid, start, stop) for pid, (start, stop) in sorted(offsets.items())),
        source_fingerprint=spec.fingerprint,
        random_seed=random_seed,
    )
