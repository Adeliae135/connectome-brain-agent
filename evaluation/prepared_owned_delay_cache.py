"""Evaluation-only single-construction cached preparation.

All numerical and transaction methods are inherited unchanged. The checked-in
preparation body has exactly one constructor-site delta versus pinned core;
ordinary dataclass validation runs on the final detached configuration.
"""
from pathlib import Path

from evaluation.prepared_owned_delay_cache_plan import (
    CORE_PREPARED, OLD_CACHE, MAX_FIXTURE_NEURONS, MAX_FIXTURE_EDGES,
    construct_owned_config, make_bound_type, verify_ast_witness, verify_source_pins,
)

ROOT = Path(__file__).resolve().parents[1]
verify_source_pins(ROOT)
verify_ast_witness((ROOT / CORE_PREPARED).read_text(encoding="utf-8"),
                   (ROOT / OLD_CACHE).read_text(encoding="utf-8"),
                   Path(__file__).read_text(encoding="utf-8"))

from core.execution.prepared_heterogeneous_circuit import (
    torch, SparseConnectivity, _copy, _projection_index_dtype,
    HeterogeneousAdExNeuron, CompiledDynamics, make_dynamics_step, make_group_projection,
)
from evaluation.prepared_delay_max_cache import (
    DelayMaxCacheLearningCPU, HeterogeneousCircuitConfiguration,
    PairSTDPParameters, ThreeFactorSTDPParameters, _ORIGINAL_MAX_DELAY,
)


def _prepare_owned_snapshot(self, config, recheck_configuration, projection_mode, dynamics_mode, bound_type, delay_tuple):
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
    self._config = config = construct_owned_config(config, graph, bound_type, delay_tuple)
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
    if self._projection_mode in ('fused_dense','fused_active_csr','fused_active_csr_i32'):
        # Build one compact target offset per original edge. Edges retain
        # their original ordering within every delay/polarity group.
        # The number of groups <= 2*ring slots; no per-slot edge copies.
        self._fused_groups = tuple(sorted(groups))
        group_ids = [0] * graph.edge_count
        for group, key in enumerate(self._fused_groups):
            for row in groups[key]:
                group_ids[row] = group
        group_index = torch.tensor(group_ids, dtype=torch.int64, device=graph.device)
        index_dtype=(_projection_index_dtype(graph.n_post,len(self._fused_groups),graph.edge_count,graph.n_pre)
                     if self._projection_mode=='fused_active_csr_i32' else torch.int64)
        self._fused_index = (group_index * graph.n_post + graph.post_indices).to(index_dtype)
        if self._projection_mode in ('fused_active_csr','fused_active_csr_i32'):
            source=graph.pre_indices.cpu()
            self._global_order=torch.argsort(source,stable=True).to(device=graph.device,dtype=index_dtype)
            counts=torch.bincount(source,minlength=graph.n_pre)
            self._global_ptr=torch.cat((torch.zeros(1,dtype=torch.int64),counts.cumsum(0))).to(device=graph.device,dtype=index_dtype)
        return
    for (delay, inhibitory), rows in sorted(groups.items()):
        index = torch.tensor(rows, dtype=torch.int64, device=graph.device)
        self._groups.append((delay, inhibitory, index, graph.pre_indices[index],
                             graph.post_indices[index], graph.weights_nS[index]))
        if self._projection_mode == 'active_csr':
            # Build the outgoing index once on CPU, including stable
            # group-local row IDs. This avoids unsupported device-side
            # bincount during preparation, not during simulation.
            source = graph.pre_indices[index].cpu()
            order = torch.argsort(source, stable=True)
            counts = torch.bincount(source, minlength=graph.n_pre)
            ptr = torch.cat((torch.zeros(1, dtype=torch.int64), counts.cumsum(0)))
            self._outgoing.append((order.to(graph.device), ptr.to(graph.device)))
    if self._projection_mode == 'compiled_group' and self._groups:
        self._compiled_projection = CompiledDynamics(
            make_group_projection(self._groups, graph.n_post), emulate_precision_casts=True)


class SingleOwnedDelayCacheLearningCPU(DelayMaxCacheLearningCPU):
    """Opt-in CPU FP32 candidate; only the owned preparation constructor differs."""

    def _prepare(self, config, recheck_configuration, projection_mode, dynamics_mode):
        # This override is invoked after the original learning constructor
        # validates its ordinary flags and presence of plasticity. Restrict
        # the optional experiment to the reviewed small valid-input path.
        if (recheck_configuration is not False or projection_mode != "fused_active_csr_i32"
                or dynamics_mode != "eager"):
            raise ValueError("unsupported isolated delay maximum cache mode")
        if type(config) is not HeterogeneousCircuitConfiguration:
            raise ValueError("expected exact original delay configuration")
        if type(config.plasticity_parameters) not in (PairSTDPParameters, ThreeFactorSTDPParameters):
            raise ValueError("unsupported isolated delay maximum cache learner")
        graph = config.connectivity
        if graph.device.type != "cpu" or graph.dtype != torch.float32:
            raise ValueError("delay maximum cache requires CPU float32")
        if (not 1 <= graph.n_pre <= MAX_FIXTURE_NEURONS
                or not 1 <= graph.n_post <= MAX_FIXTURE_NEURONS
                or not 0 <= graph.edge_count <= MAX_FIXTURE_EDGES):
            raise ValueError("outside bounded delay cache fixture")
        bound_type, delay_tuple = make_bound_type(
            config, HeterogeneousCircuitConfiguration, _ORIGINAL_MAX_DELAY)
        # Exactly the original detached graph/record copy, full fingerprint,
        # projection setup and independent graph guard. No class/identity
        # replacement after this binding, no overriding validation or numerics.
        _prepare_owned_snapshot(
            self, config, recheck_configuration, projection_mode, dynamics_mode,
            bound_type, delay_tuple)
        if (type(self._config) is not bound_type
                or self._config is not self._bound_config
                or self._config.delay_steps is not config.delay_steps
                or self._config.connectivity is graph):
            raise RuntimeError("original preparation did not preserve private delay binding")
