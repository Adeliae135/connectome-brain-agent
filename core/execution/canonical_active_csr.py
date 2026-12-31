"""Direct opt-in fixed CPU FP32 active-CSR engine using canonical edge IDs.

The original engine remains the default.  This subclass shares its exact
configuration/dynamics/checkpoint path; only group preparation and active
projection are replaced.  All canonical tensors and graph guards remain.
"""
from __future__ import annotations

from copy import deepcopy
from dataclasses import replace

import torch

from core.heterogeneous_adex import HeterogeneousAdExNeuron
from core.heterogeneous_adex_circuit import HeterogeneousCircuitConfiguration
from core.sparse_connectivity import SparseConnectivity
from core.execution.prepared_heterogeneous_circuit import (
    PreparedFixedCircuit, _copy, CompiledDynamics, make_dynamics_step,
)
from core.execution.canonical_csr_layout import validate_canonical_tile

MAX_NEURONS = 65_536
MAX_EDGES = 1_048_576
MAX_DELAY = 16
MAX_GROUPS = 32
MAX_STEPS = 64
MAX_BATCH = 4
VALIDATION_TILE = 4096
_GRAPH = ("pre_indices", "post_indices", "weights_nS", "is_inhibitory")


def _metadata(t):
    storage = t.untyped_storage()
    return (storage.data_ptr(), storage.nbytes(), t.storage_offset(),
            tuple(t.shape), tuple(t.stride()), t.dtype, t.device)


def _require_exact_int64(t, shape):
    if (type(t) is not torch.Tensor or t.device.type != "cpu"
            or t.layout != torch.strided or t.dtype != torch.int64
            or tuple(t.shape) != shape or not t.is_contiguous()
            or t.storage_offset() != 0
            or t.untyped_storage().nbytes() != 8 * t.numel()):
        raise ValueError("invalid canonical CSR tensor layout")


class CanonicalActiveCSRFixedCircuit(PreparedFixedCircuit):
    """Explicit CPU FP32 fixed active-CSR profile, bounded and non-default."""

    def __init__(self, config, *, recheck_configuration=False):
        if type(config) is not HeterogeneousCircuitConfiguration:
            raise ValueError("exact circuit configuration required")
        graph = config.connectivity
        if (type(graph) is not SparseConnectivity or graph.device.type != "cpu"
                or graph.dtype != torch.float32 or config.plasticity_parameters is not None
                or not 1 <= graph.n_pre == graph.n_post <= MAX_NEURONS
                or not 0 <= graph.edge_count <= MAX_EDGES
                or not 1 <= config.max_delay <= MAX_DELAY):
            raise ValueError("bounded fixed CPU FP32 configuration required")
        # Native constructor invokes this class's direct _prepare; it never
        # constructs the original four redundant group tensors.
        super().__init__(config, recheck_configuration=recheck_configuration,
                         projection_mode="active_csr", dynamics_mode="eager")
        self._group_binding = self._groups
        self._outgoing_binding = self._outgoing
        self._delay_binding = self._config.delay_steps
        self._bindings = tuple((name, t, _metadata(t)) for name, t in self._retained_slots())
        self._check_static_graph()
        self._check_csr_ownership()

    def _prepare(self, config, recheck_configuration, projection_mode, dynamics_mode):
        if projection_mode != 'active_csr' or dynamics_mode != 'eager':
            raise ValueError("canonical CSR requires eager active_csr")
        if dynamics_mode not in ('eager','compiled','compiled_precise'):
            raise ValueError('dynamics_mode must be eager, compiled or compiled_precise')
        if projection_mode not in ('dense', 'active_csr', 'fused_dense', 'compiled_group', 'fused_active_csr', 'fused_active_csr_i32'):
            raise ValueError('projection_mode must be dense, active_csr, fused_dense, compiled_group, fused_active_csr or fused_active_csr_i32')
        # The shared compiler guard must not silently change the precision of
        # the original non-precise compiled dynamics mode.
        if projection_mode == 'compiled_group' and dynamics_mode == 'compiled':
            raise ValueError('compiled_group requires eager or compiled_precise dynamics')
        self._projection_mode = projection_mode
        self._compiled_projection = None
        self._compiled_learning = None
        if type(recheck_configuration) is not bool:
            raise TypeError("recheck_configuration must be boolean")
        self._recheck_configuration = recheck_configuration
        g = config.connectivity
        graph = SparseConnectivity(_copy(g.pre_indices), _copy(g.post_indices),
                                   _copy(g.weights_nS), _copy(g.is_inhibitory), g.n_pre, g.n_post)
        # Own the static records as well as the graph tensors. Never use a
        # cached digest for caller-owned mutable configuration.
        self._config = config = replace(
            config, connectivity=graph, neurons=deepcopy(config.neurons),
            conductance=deepcopy(config.conductance),
            plasticity_parameters=deepcopy(config.plasticity_parameters))
        self._bound_config = config
        self._bound_dimensions = (graph.n_pre, graph.n_post)
        self._fingerprint = config.fingerprint()
        self._neuron_fingerprint = config.neurons.fingerprint(
            dt_ms=config.dt_ms, substeps=config.substeps)
        # Exact tensor guard catches even value changes not reflected by
        # PyTorch's version counter (e.g. private .data writes). Graph values
        # are finite; distinguish signed zero in weights for digest identity.
        self._graph_guard = tuple(_copy(getattr(graph, name)) for name in
                                  ("pre_indices", "post_indices", "weights_nS", "is_inhibitory"))
        self._weight_sign_guard = torch.signbit(graph.weights_nS)
        self._model = HeterogeneousAdExNeuron(config.neurons)
        self._parameters = self._model._vectors(graph.device, graph.dtype)
        p = config.conductance
        self._decay_exc = torch.exp(graph.weights_nS.new_tensor(-config.dt_ms / p.excitatory_decay_ms))
        self._decay_inh = torch.exp(graph.weights_nS.new_tensor(-config.dt_ms / p.inhibitory_decay_ms))
        self._compiled_dynamics = None
        if dynamics_mode in ('compiled','compiled_precise'):
            self._compiled_dynamics = CompiledDynamics(make_dynamics_step(
                self._parameters, config.conductance, self._decay_exc, self._decay_inh,
                dt_ms=config.dt_ms, substeps=config.substeps),
                emulate_precision_casts=dynamics_mode=='compiled_precise')
        # Partition once from the original stable edge order. No Boolean
        # advanced indexing or torch.any calls inside the projection loop.
        groups = {}
        polarity = graph.is_inhibitory.cpu().tolist()
        for row, delay in enumerate(config.delay_steps):
            groups.setdefault((delay, polarity[row]), []).append(row)
        self._groups = []
        self._outgoing = []
        self._fused_groups = ()
        self._fused_index = None
        self._global_order = self._global_ptr = None
        # Unlike the pinned original, build the CSR directly with canonical
        # global row IDs.  Source and sort temporaries are one group only.
        # No copy of all group endpoints/weights or old local orders survives.
        if len(groups) > MAX_GROUPS:
            raise ValueError("too many canonical CSR groups")
        for (delay, inhibitory), rows in sorted(groups.items()):
            index = torch.tensor(rows, dtype=torch.int64, device=graph.device)
            source = graph.pre_indices.index_select(0, index)
            order = index.index_select(0, torch.argsort(source, stable=True))
            counts = torch.bincount(source, minlength=graph.n_pre)
            ptr = torch.cat((torch.zeros(1, dtype=torch.int64), counts.cumsum(0)))
            # The inherited numerical chunk unpacks six fields, but its
            # active-only branch never uses pre; our override gathers
            # canonical post and weights without any group-local copies.
            self._groups.append((delay, inhibitory, None, None, None, None))
            self._outgoing.append((order, ptr))
            del index, source, counts, order, ptr

    def _retained_slots(self):
        graph = self._config.connectivity
        out = [("graph." + k, getattr(graph, k)) for k in _GRAPH]
        out.extend(("guard." + k, t) for k, t in zip(_GRAPH, self._graph_guard, strict=True))
        out.append(("guard.weight_sign", self._weight_sign_guard))
        for order, ptr in self._outgoing:
            out.extend((("csr.order", order), ("csr.ptr", ptr)))
        out.extend(("neuron_parameter." + k, t) for k, t in vars(self._parameters).items())
        out.extend((("decay.excitatory", self._decay_exc), ("decay.inhibitory", self._decay_inh)))
        return out

    def _check_csr_ownership(self):
        # No CSR backing may overlap another named retained tensor (including
        # canonical graph and exact guard copies).  Empty non-CSR slots are OK.
        spans = []
        for name, t in self._retained_slots():
            if type(t) is not torch.Tensor or t.device.type != "cpu" or t.layout != torch.strided:
                raise ValueError("invalid retained tensor")
            p, n, *_ = _metadata(t)
            if n and not p:
                raise ValueError("invalid retained backing")
            spans.append((name, p, p + n))
        for i, (name, start, stop) in enumerate(spans):
            if name in ("csr.order", "csr.ptr"):
                if start >= stop:
                    raise ValueError("empty nonempty-group CSR backing")
                for j, (_, a, b) in enumerate(spans):
                    if i != j and max(start, a) < min(stop, b):
                        raise ValueError("canonical CSR backing overlaps another tensor")

    def _check_static_graph(self):
        super()._check_static_graph()  # full original graph and sign-bit guard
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
                previous = validate_canonical_tile(tile.tolist(), source.tolist(), actual.tolist(),
                                                    flags.tolist(), self._config.delay_steps,
                                                    key, graph.edge_count, previous)
            covered += size
        if covered != graph.edge_count:
            raise ValueError("canonical CSR partition does not cover graph")

    def _project_active_group(self, current, active, rows, post, weights, plasticity, group):
        if rows is not None or post is not None or weights is not None or plasticity is not None:
            raise ValueError("canonical fixed projection received unsupported group data")
        graph = self._config.connectivity
        projected = current.new_zeros(current.shape)
        order, ptr = self._outgoing[group]
        for batch_id, active_pre in enumerate(active):
            if active_pre.numel() == 0:
                continue
            # Inherited CSR expansion sorts the selected IDs. Since each
            # original group's local IDs map monotonically to canonical
            # rows, this is the identical original accumulation order.
            selected = self._active_group_rows(active_pre, order, ptr)
            if selected.numel() == 0:
                continue
            increments = graph.weights_nS.index_select(0, selected)
            projected[batch_id].index_add_(0, graph.post_indices.index_select(0, selected), increments)
        return projected

    def simulate(self, current_pA, *, initial_state=None):
        if (type(current_pA) is not torch.Tensor or current_pA.ndim != 3
                or not 1 <= current_pA.shape[0] <= MAX_STEPS
                or not 1 <= current_pA.shape[1] <= MAX_BATCH):
            raise ValueError("bounded canonical CSR chunk required")
        return super().simulate(current_pA, initial_state=initial_state)
