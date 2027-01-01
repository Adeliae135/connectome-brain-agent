"""Opt-in exact CPU canonical CSR validation with bounded tensor predicates.

Source-only experimental candidate: inherits direct canonical preparation,
ownership, projection, numerical/chunk/checkpoint behavior and public bounds.
No persistent edge or delay copy, no relaxed integrity gate or default change.
"""
from __future__ import annotations

from operator import itemgetter

import torch

from core.execution.canonical_active_csr import (
    CanonicalActiveCSRFixedCircuit, MAX_DELAY, MAX_GROUPS, VALIDATION_TILE,
    _metadata, _require_exact_int64,
)
from core.execution.prepared_heterogeneous_circuit import PreparedFixedCircuit


def validate_canonical_tensor_tile(rows, expected_sources, actual_sources, flags,
                                   delays, key, edge_count, previous=(-1, -1)):
    """Exact admitted CPU tensor domain of the scalar canonical tile oracle.

    The caller's immutable delay tuple is constructor-validated and bound by
    identity. Each selected delay is still checked; no digest, cached verdict,
    version-counter shortcut, or full retained delay/edge map is introduced.
    """
    vectors = (rows, expected_sources, actual_sources, flags)
    if any(type(t) is not torch.Tensor or t.device.type != "cpu"
           or t.layout != torch.strided or t.ndim != 1 for t in vectors):
        raise ValueError("canonical CSR tile tensor domain")
    if (rows.dtype != torch.int64 or expected_sources.dtype != torch.int64
            or actual_sources.dtype != torch.int64 or flags.dtype != torch.bool):
        raise ValueError("canonical CSR tile tensor domain")
    n = rows.numel()
    if not all(t.numel() == n for t in vectors):
        raise ValueError("canonical CSR tile lengths differ")
    if (n > VALIDATION_TILE or type(edge_count) is not int or edge_count < 0
            or type(delays) is not tuple or len(delays) != edge_count
            or type(key) is not tuple or len(key) != 2
            or type(key[0]) is not int or not 1 <= key[0] <= MAX_DELAY
            or type(key[1]) is not bool
            or type(previous) is not tuple or len(previous) != 2
            or any(type(v) is not int for v in previous)):
        raise ValueError("canonical CSR tile tensor domain")
    if n == 0:
        return previous
    delay, inhibitory = key
    if (bool(((rows < 0) | (rows >= edge_count)).any())
            or bool((expected_sources < 0).any())
            or not torch.equal(actual_sources, expected_sources)
            or not bool((flags == inhibitory).all())):
        raise ValueError("invalid canonical CSR row membership or order")
    # The original lexicographic order in (source, canonical row) is required,
    # including transitions across bounded validation tiles. Strict row order
    # only within each source interval preserves stable accumulation order.
    if (int(expected_sources[0]), int(rows[0])) <= previous:
        raise ValueError("invalid canonical CSR row membership or order")
    if n > 1:
        s0, s1 = expected_sources[:-1], expected_sources[1:]
        r0, r1 = rows[:-1], rows[1:]
        if not bool(((s1 > s0) | ((s1 == s0) & (r1 > r0))).all()):
            raise ValueError("invalid canonical CSR row membership or order")
    # Row IDs were just range-validated. The original delay tuple contains
    # only constructor-validated Python int values. C-level itemgetter and
    # tuple equality check every actual immutable delay, with one bounded
    # row-to-host conversion and no per-edge Python predicate loop.
    ids = rows.tolist()
    selected = (delays[ids[0]],) if n == 1 else itemgetter(*ids)(delays)
    if selected != (delay,) * n:
        raise ValueError("invalid canonical CSR row membership or order")
    return int(expected_sources[-1]), int(rows[-1])


class VectorizedCanonicalActiveCSRFixedCircuit(CanonicalActiveCSRFixedCircuit):
    """Explicit CPU FP32 fixed active-CSR candidate; never selected by default."""

    def _check_static_graph(self):
        # Exact original tensor and sign-bit guard, followed by the same
        # canonical structural gate below. Do not invoke the scalar canonical
        # tile implementation as well; this subclass replaces only its predicate.
        PreparedFixedCircuit._check_static_graph(self)
        if (self._projection_mode != "active_csr" or self._learner is not None
                or self._compiled_dynamics is not None or self._compiled_projection is not None
                or self._compiled_learning is not None
                or self._groups is not self._group_binding
                or self._outgoing is not self._outgoing_binding
                or self._config.delay_steps is not self._delay_binding
                or self._fused_groups != () or self._fused_index is not None
                or self._global_order is not None or self._global_ptr is not None):
            raise ValueError("canonical CSR execution profile or binding changed")
        current = self._retained_slots()
        if len(current) != len(self._bindings):
            raise ValueError("canonical CSR tensor binding changed")
        for (name, t), (original_name, original, metadata) in zip(current, self._bindings, strict=True):
            if name != original_name or t is not original or _metadata(t) != metadata:
                raise ValueError("canonical CSR tensor binding changed")

        graph = self._config.connectivity
        if len(self._groups) != len(self._outgoing) or len(self._groups) > MAX_GROUPS:
            raise ValueError("invalid canonical CSR group layout")

        # The canonical graph and immutable delays have already been
        # validated. Check each exact group key, source interval, and stable
        # canonical row in bounded tiles. Distinct keys + strict row order
        # within their true source intervals + total E proves full disjoint
        # coverage: a row cannot belong to two groups or two source intervals.
        previous_key = None
        covered = 0
        for group, (order, ptr) in zip(self._groups, self._outgoing, strict=True):
            delay, inh, rows, pre, post, weights = group
            key = (delay, inh)
            if (type(delay) is not int or not 1 <= delay <= MAX_DELAY
                    or type(inh) is not bool or (previous_key is not None and key <= previous_key)
                    or any(v is not None for v in (rows, pre, post, weights))):
                raise ValueError("invalid canonical CSR group key/cache")
            previous_key = key
            size = order.numel()
            _require_exact_int64(order, (size,))
            _require_exact_int64(ptr, (graph.n_pre + 1,))
            if (size < 1 or int(ptr[0]) != 0 or int(ptr[-1]) != size
                    or bool((ptr[1:] < ptr[:-1]).any())):
                raise ValueError("invalid canonical CSR pointer")
            previous = (-1, -1)
            for start in range(0, size, VALIDATION_TILE):
                stop = min(size, start + VALIDATION_TILE)
                tile = order[start:stop]
                if bool(((tile < 0) | (tile >= graph.edge_count)).any()):
                    raise ValueError("canonical CSR row outside graph")
                # searchsorted(right=True) skips repeated pointer values and
                # maps each half-open row position to its one source interval.
                source = torch.searchsorted(ptr[1:], torch.arange(start, stop, dtype=torch.int64),
                                            right=True)
                actual = graph.pre_indices.index_select(0, tile)
                flags = graph.is_inhibitory.index_select(0, tile)
                previous = validate_canonical_tensor_tile(tile, source, actual, flags,
                                                         self._config.delay_steps, key,
                                                         graph.edge_count, previous)
            covered += size
        if covered != graph.edge_count:
            raise ValueError("canonical CSR partition does not cover graph")

