"""Prepared AdEx circuits with transactional chunk validation.

This opt-in reference optimization owns a detached graph copy, prepartitions
delay/polarity indexes and caches immutable neuron parameters and synaptic
decays. Separate fixed and learning entry points preserve event semantics.
"""
from __future__ import annotations

from contextlib import ExitStack
from copy import deepcopy
from dataclasses import dataclass, replace
import math
import torch

from core.adaptive_dynamics import (
    AdExState, ConductanceState, SynapticCurrent, _integrate_adex_step, _integrate_conductance_step,
)
from core.heterogeneous_adex import HeterogeneousAdExNeuron
from core.heterogeneous_adex_runtime_state import HeterogeneousAdExRuntimeState
from core.heterogeneous_adex_circuit import (
    HeterogeneousCircuitConfiguration, HeterogeneousCircuitState, HeterogeneousCircuitTrace,
)
from core.sparse_connectivity import SparseConnectivity
from core.delayed_three_factor_stdp import DelayedThreeFactorSTDP
from core.compiled_dynamics import CompiledDynamics, make_dynamics_step
from core.compiled_group_projection import make_group_projection
from core.compiled_plasticity import (
    CompiledPlasticity, _range_finite, _range_nonnegative, _range_weight_valid,
    plasticity_valid, pack, unpack,
)


def _projection_index_dtype(n_post,groups,edges,n_pre):
    """Bound the entire compact index domain before any conversion."""
    limit=torch.iinfo(torch.int32).max
    if min(n_post,n_pre)<1 or min(groups,edges)<0 or max(n_pre,edges,groups*n_post)>limit:
        raise ValueError("compact projection index domain exceeds int32")
    return torch.int32


def _copy(t):
    return t.detach().clone().contiguous()



def _flat_history_local_step(learner, emitted, state, *, logical_step, dt_ms):
    """Opt-in eager equivalent of native local-step history lookup.

    The caller owns the validated learner and native checkpoint. Preserve
    the reference's exact arithmetic and update order, changing only how
    each boolean arrival is read from the delay-major native history.
    """
    g, p = learner.graph, learner.config
    if learner._delay_tensor is None:
        learner._delay_tensor = torch.tensor(learner.delays, device=g.device, dtype=torch.int64)
    slots = (logical_step % learner.max_delay - learner._delay_tensor).remainder(learner.max_delay)
    batch = emitted.shape[0]
    indices = slots * (batch * g.n_pre) + g.pre_indices
    # reshape copies a noncontiguous input if necessary, in logical order.
    if batch == 1:
        arrivals = state.spike_history.reshape(-1).index_select(0, indices).unsqueeze(0)
    else:
        offsets = torch.arange(batch, device=g.device, dtype=torch.int64) * g.n_pre
        indices = indices.unsqueeze(0) + offsets.unsqueeze(1)
        arrivals = state.spike_history.reshape(-1).index_select(0, indices.reshape(-1)).reshape(batch, g.edge_count)
    event = arrivals.to(g.dtype)
    post = emitted.to(g.dtype)
    arrival_trace = state.arrival_trace * math.exp(-dt_ms / p.tau_plus_ms)
    post_trace = state.post_trace * math.exp(-dt_ms / p.tau_minus_ms)
    delta = (p.a_plus * arrival_trace * post.index_select(1, g.post_indices)
             - p.a_minus * post_trace.index_select(1, g.post_indices) * event)
    history = state.spike_history.clone()
    history[logical_step % learner.max_delay] = emitted
    return arrival_trace + event, post_trace + post, delta, history


@dataclass(frozen=True)
class PreparedSpikeTrace:
    """Explicit fixed-circuit spike readout, without analog step traces."""
    spikes: torch.Tensor
    final_state: HeterogeneousCircuitState


class PreparedFixedCircuit:
    """Run identical fixed-weight dynamics with no per-step host validation.

    Static configuration is copied, validated and bound at preparation.
    Current/checkpoint are validated before execution, and all returned trace
    states/currents and the full boundary checkpoint are validated before
    publishing a chunk result. Static digests bind the privately owned
    snapshot once; exact graph guards and all checkpoint state checks remain.
    Set recheck_configuration=True for a full rehash diagnostic.
    No caller tensor is changed on failure. The experimental active_csr mode
    selects only emitted outgoing rows, preserves group-local order, and
    leaves all learning and integrity checks enabled. Opt-in compiled dynamics
    uses the shared numerical kernel only, preserving all caller-side checks.
    Experimental fused_dense
    uses one flat reduction and the same group-to-ring additions. Experimental
    compiled_group compiles only fresh group sums with precision casts enabled;
    separate ring writes and emission-time weights preserve scheduling. Experimental
    fused_active_csr expands outgoing edges globally once per batch, rather
    than per delay/polarity group. The i32 variant narrows only the private
    projection indices after range checks, never the canonical graph/learning. Dense remains default.
    """

    def __init__(self, config: HeterogeneousCircuitConfiguration, *, recheck_configuration=False, projection_mode='dense', dynamics_mode='eager'):
        if config.plasticity_parameters is not None:
            raise ValueError("prepared circuit supports fixed weights only")
        self._prepare(config, recheck_configuration, projection_mode, dynamics_mode)
        self._learner = None

    def _prepare(self, config, recheck_configuration, projection_mode, dynamics_mode):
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

    def _project_compiled_group(self, emitted, plasticity, step, pending_exc, pending_inh):
        if self._compiled_projection is None:
            # Empty graph: no groups and no ring additions.
            return
        graph = self._config.connectivity
        weights = graph.weights_nS if plasticity is None else plasticity.weights_nS
        projected = self._compiled_projection(emitted, weights)
        for (delay, inh, *_), values in zip(self._groups, projected, strict=True):
            target = pending_inh if inh else pending_exc
            target[(step + delay) % pending_exc.shape[0]].add_(values)

    def _project_fused_dense(self, current, emitted, plasticity, step, pending_exc, pending_inh):
        """Reduce all groups in one index_add without changing ring ordering.

        The fresh output has at most the number of elements allowed for both
        configured delay rings (pending_shape was checked before the loop).
        Keep the separate group-to-ring additions: no sum directly into an
        existing pending slot, no addition into groups that do not exist, and
        no change to untouched ring slots (including signed zero).
        """
        if not self._fused_groups:
            return
        graph = self._config.connectivity
        batch, count = current.shape
        increments = emitted.index_select(1, graph.pre_indices).to(graph.dtype)
        weights = graph.weights_nS if plasticity is None else plasticity.weights_nS
        increments = increments * weights
        flat = current.new_zeros((batch, len(self._fused_groups) * count))
        flat.index_add_(1, self._fused_index, increments)
        grouped = flat.view(batch, len(self._fused_groups), count)
        max_delay = pending_exc.shape[0]
        for group, (delay, inhibitory) in enumerate(self._fused_groups):
            target = pending_inh if inhibitory else pending_exc
            target[(step + delay) % max_delay].add_(grouped[:, group, :])

    def _project_fused_active(self,current,emitted,plasticity,step,pending_exc,pending_inh):
        """One global outgoing selection per batch; original ring additions.

        No edge is visited for projection unless its source emitted. Expanded
        global rows are sorted by original edge order and reduced into fresh
        group sums. Dynamic CSR sizing still involves a host decision.
        """
        if not self._fused_groups:
            return
        graph=self._config.connectivity
        batch,count=current.shape
        flat=current.new_zeros((batch,len(self._fused_groups)*count))
        for b,emitted_row in enumerate(emitted.unbind(0)):
            active=emitted_row.nonzero(as_tuple=False).flatten()
            if active.numel()==0:
                continue
            rows=self._active_group_rows(active,self._global_order,self._global_ptr)
            if rows.numel()==0:
                continue
            weights=graph.weights_nS if plasticity is None else plasticity.weights_nS[b]
            flat[b].index_add_(0,self._fused_index.index_select(0,rows),weights.index_select(0,rows))
        grouped=flat.view(batch,len(self._fused_groups),count)
        for group,(delay,inhibitory) in enumerate(self._fused_groups):
            target=pending_inh if inhibitory else pending_exc
            target[(step+delay)%pending_exc.shape[0]].add_(grouped[:,group,:])

    @staticmethod
    def _active_group_rows(active_pre, order, ptr):
        """Select only outgoing rows and return original group order.

        This follows the CSR expansion used by ActiveEventProjector, with an
        extra sort to retain the established delay/polarity summation order.
        The dynamically sized selection may incur device synchronization.
        """
        starts = ptr.index_select(0, active_pre)
        counts = ptr.index_select(0, active_pre + 1) - starts
        total = int(counts.sum().item())
        if total == 0:
            return order[:0]
        owners = torch.repeat_interleave(
            torch.arange(active_pre.numel(), device=order.device, dtype=torch.int64),
            counts, output_size=total)
        offsets = torch.arange(total, device=order.device, dtype=torch.int64) - (counts.cumsum(0) - counts).index_select(0, owners)
        selected = order.index_select(0, starts.index_select(0, owners) + offsets)
        return torch.sort(selected).values

    def _project_active_group(self, current, active, rows, post, weights, plasticity, group):
        # Each batch row is independent; duplicate postsynaptic edges are
        # accumulated in the original row order, including duplicate pairs.
        projected = current.new_zeros(current.shape)
        order, ptr = self._outgoing[group]
        for batch_id, active_pre in enumerate(active):
            if active_pre.numel() == 0:
                continue
            selected = self._active_group_rows(active_pre, order, ptr)
            if selected.numel() == 0:
                continue
            if plasticity is None:
                increments = weights.index_select(0, selected)
            else:
                # Select learned weights at emission time, before STDP update.
                increments = plasticity.weights_nS[batch_id].index_select(0, rows.index_select(0, selected))
            projected[batch_id].index_add_(0, post.index_select(0, selected), increments)
        return projected

    def _use_aggregate_static_graph_guard(self):
        # Measured on the default fixed eager dense MPS path only.
        # CPU, learning and other opt-in execution paths retain the native guard.
        return (self._config.connectivity.device.type == "mps"
                and self._learner is None and self._projection_mode == "dense"
                and self._compiled_dynamics is None)

    def _check_static_graph(self):
        if self._config is not self._bound_config:
            raise ValueError("prepared static configuration changed; reprepare circuit")
        graph = self._config.connectivity
        if (graph.n_pre, graph.n_post) != self._bound_dimensions:
            raise ValueError("prepared static graph changed; reprepare circuit")
        names = ("pre_indices", "post_indices", "weights_nS", "is_inhibitory")
        if self._use_aggregate_static_graph_guard():
            values = []
            for name, original in zip(names, self._graph_guard, strict=True):
                value = getattr(graph, name)
                if (value.shape != original.shape or value.dtype != original.dtype
                        or value.device != original.device):
                    raise ValueError("prepared static graph changed; reprepare circuit")
                values.append((value, original))
            # Exact same tensor equality and signed-zero predicates; only
            # one final device-to-host scalar decision on the measured path.
            predicates = [(value == original).all() for value, original in values]
            predicates.append((torch.signbit(graph.weights_nS) == self._weight_sign_guard).all())
            if not bool(torch.stack(predicates).all()):
                raise ValueError("prepared static graph changed; reprepare circuit")
        else:
            for name, original in zip(names, self._graph_guard):
                value = getattr(graph, name)
                if (value.shape != original.shape or value.dtype != original.dtype
                        or value.device != original.device or not torch.equal(value, original)):
                    raise ValueError("prepared static graph changed; reprepare circuit")
            if not torch.equal(torch.signbit(graph.weights_nS), self._weight_sign_guard):
                raise ValueError("prepared static graph changed; reprepare circuit")

    def _validate_checkpoint(self, state):
        if self._recheck_configuration:
            state.validate(self._config)
        else:
            state._validate_prepared(self._config, self._fingerprint,
                                     self._neuron_fingerprint, self._learner)

    def _capture_neuron(self, neural, step):
        config = self._config
        if self._recheck_configuration:
            return HeterogeneousAdExRuntimeState.capture(
                neural, configuration=config.neurons, logical_step=step,
                dt_ms=config.dt_ms, substeps=config.substeps)
        return HeterogeneousAdExRuntimeState._capture_bound(
            neural, logical_step=step, neuron_ids=config.neurons.neuron_ids,
            fingerprint=self._neuron_fingerprint)

    @property
    def config_fingerprint(self):
        return self._fingerprint

    @torch.no_grad()
    def simulate(self, current_pA: torch.Tensor, *,
                 initial_state: HeterogeneousCircuitState | None = None) -> HeterogeneousCircuitTrace:
        return self._simulate(current_pA, initial_state=initial_state)

    @property
    def dynamics_backend_compile_calls(self):
        return 0 if self._compiled_dynamics is None else self._compiled_dynamics.backend_compile_calls

    @property
    def projection_backend_compile_calls(self):
        return 0 if self._compiled_projection is None else self._compiled_projection.backend_compile_calls

    @property
    def learning_backend_compile_calls(self):
        return {} if self._compiled_learning is None else self._compiled_learning.backend_compile_calls

    def _simulate(self, current_pA, *, initial_state=None, modulator=None):
        if self._compiled_dynamics is None and self._compiled_projection is None and self._compiled_learning is None:
            return self._simulate_body(current_pA, initial_state=initial_state, modulator=modulator)
        with ExitStack() as stack:
            if self._compiled_dynamics is not None:
                stack.enter_context(self._compiled_dynamics.guard())
            if self._compiled_projection is not None:
                stack.enter_context(self._compiled_projection.guard())
            if self._compiled_learning is not None:
                stack.enter_context(self._compiled_learning.guard())
            return self._simulate_body(current_pA, initial_state=initial_state, modulator=modulator)

    def _simulate_body(self, current_pA, *, initial_state=None, modulator=None, spike_only=False):
        self._check_static_graph()
        config = self._config
        graph = config.connectivity
        learner = self._learner
        reward_mode = isinstance(learner, DelayedThreeFactorSTDP)
        if spike_only and (learner is not None or modulator is not None):
            raise ValueError("spike-only result is fixed-weight only")
        if current_pA.ndim != 3 or min(current_pA.shape) < 1 or current_pA.shape[2] != graph.n_pre:
            raise ValueError("current must be [time, batch, ordered neuron]")
        if current_pA.device != graph.device or current_pA.dtype != graph.dtype or not torch.isfinite(current_pA).all():
            raise ValueError("current must be finite and match graph device and dtype")
        steps, batch, count = current_pA.shape
        reward_active = None
        if reward_mode:
            if (not torch.is_tensor(modulator) or modulator.shape != (steps, batch)
                    or modulator.device != graph.device or modulator.dtype != graph.dtype):
                raise ValueError("three-factor circuit requires finite [time, batch] modulator")
            # Snapshot the exact signal used by both schedule and updates.
            modulator = _copy(modulator)
            if not torch.isfinite(modulator).all():
                raise ValueError("three-factor circuit requires finite [time, batch] modulator")
            if (self._skip_zero_reward and
                    learner.reward_parameters.learning_rate <= torch.finfo(graph.dtype).max):
                # One bounded host transfer per chunk, never per-step sync.
                reward_active = (modulator != 0).any(dim=1).cpu().tolist()
        elif modulator is not None:
            raise ValueError("modulator is only valid for three-factor circuit")
        queue_shape = config.pending_shape(batch)
        if initial_state is None:
            neural = self._model.initial_state(batch, device=graph.device, dtype=graph.dtype)
            syn = ConductanceState(current_pA.new_zeros((batch, count)), current_pA.new_zeros((batch, count)))
            pending_exc = current_pA.new_zeros(queue_shape)
            pending_inh = torch.zeros_like(pending_exc)
            start = 0
            plasticity = learner.initial_state(batch) if learner is not None else None
        else:
            self._validate_checkpoint(initial_state)
            neural = initial_state.neuron.neuron
            if neural.voltage_mV.shape != (batch, count):
                raise ValueError("checkpoint batch does not match request")
            syn = initial_state.synapse
            pending_exc = _copy(initial_state.pending_excitatory_nS)
            pending_inh = _copy(initial_state.pending_inhibitory_nS)
            start = initial_state.neuron.logical_step
            plasticity = initial_state.plasticity

        # The factored representation exists only within the private
        # numerical chunk. Native input/output checkpoints remain exact.
        layout = None if self._compiled_learning is None else self._compiled_learning.arrival_layout
        if layout is not None:
            plasticity = layout.compress(plasticity)
        eligibility_layout = None if self._compiled_learning is None else self._compiled_learning.eligibility_layout
        if eligibility_layout is not None:
            plasticity = pack(eligibility_layout.compress(unpack(plasticity)), 'reward')
        (v, w, s, exc, inh, neural, syn, pending_exc, pending_inh,
         plasticity, valid) = self._run_tensor_chunk(
            current_pA, neural, syn, pending_exc, pending_inh, plasticity,
            start=start, modulator=modulator, reward_active=reward_active)
        if not valid:
            raise ValueError("non-finite or invalid prepared circuit trace/state; chunk rejected")
        if layout is not None:
            plasticity = layout.expand(plasticity)
        if eligibility_layout is not None:
            plasticity = pack(eligibility_layout.expand(unpack(plasticity)), 'reward')
        state = HeterogeneousCircuitState(
            self._capture_neuron(neural, start + steps),
            ConductanceState(_copy(syn.excitatory_nS), _copy(syn.inhibitory_nS)),
            pending_exc, pending_inh, self._fingerprint, plasticity,
        )
        self._check_static_graph()
        self._validate_checkpoint(state)
        if spike_only:
            if any(t is not None for t in (v,w,exc,inh)):
                raise ValueError("spike-only kernel returned unexpected analog trace")
            if s.dtype!=torch.bool or s.shape!=(steps,batch,count):
                raise ValueError("invalid spike-only trace")
            return PreparedSpikeTrace(s,state)
        if any(t is None for t in (v,w,exc,inh)):
            raise ValueError("full trace requires every analog field")
        return HeterogeneousCircuitTrace(v, w, s, exc, inh, state)

    def _run_tensor_chunk(self, current_pA, neural, syn, pending_exc, pending_inh,
                          plasticity, *, start, modulator, reward_active):
        """Private numerical body; caller owns rings and checks input/output.

        The existing outer transaction always validates static configuration,
        inputs and checkpoint and rejects the returned device validity flag
        before exposing any result. No public unchecked entry point.
        Dynamic active_csr and fused_active_csr selection is not capture-compatible.
        """
        config = self._config
        graph = config.connectivity
        learner = self._learner
        reward_mode = isinstance(learner, DelayedThreeFactorSTDP)
        _, batch, count = current_pA.shape
        max_delay = pending_exc.shape[0]
        valid = torch.ones((), dtype=torch.bool, device=graph.device)
        voltages, adaptations, spikes, excitatory, inhibitory = [], [], [], [], []
        for offset, current in enumerate(current_pA.unbind(0)):
            step = start + offset
            slot = step % max_delay
            if self._compiled_dynamics is None:
                synaptic = _integrate_conductance_step(
                    neural.voltage_mV, syn, pending_exc[slot], pending_inh[slot],
                    config.conductance, self._decay_exc, self._decay_inh,
                )
                pending_exc[slot].zero_()
                pending_inh[slot].zero_()
                syn = synaptic.state
                neural, emitted = _integrate_adex_step(
                    current, neural, self._parameters, dt_ms=config.dt_ms,
                    synaptic_current_pA=synaptic.total_pA, substeps=config.substeps,
                )
            else:
                v_step,w_step,g_exc,g_inh,emitted,exc_current,inh_current,total = self._compiled_dynamics(
                    current, neural.voltage_mV, neural.adaptation_pA, syn.excitatory_nS, syn.inhibitory_nS,
                    pending_exc[slot], pending_inh[slot])
                # The pure kernel consumed the old slot and produced fresh
                # state/current tensors; only now clear the due events.
                pending_exc[slot].zero_()
                pending_inh[slot].zero_()
                neural = AdExState(v_step,w_step)
                syn = ConductanceState(g_exc,g_inh)
                synaptic = SynapticCurrent(total,exc_current,inh_current,syn)
            if self._projection_mode in ('fused_active_csr','fused_active_csr_i32'):
                self._project_fused_active(current,emitted,plasticity,step,pending_exc,pending_inh)
            elif self._projection_mode == 'fused_dense':
                self._project_fused_dense(current, emitted, plasticity, step, pending_exc, pending_inh)
            elif self._projection_mode == 'compiled_group':
                self._project_compiled_group(emitted, plasticity, step, pending_exc, pending_inh)
            else:
                active = None
                if self._projection_mode == 'active_csr':
                    active = [row.nonzero(as_tuple=False).flatten() for row in emitted.unbind(0)]
                for group, (delay, inh, rows, pre, post, weights) in enumerate(self._groups):
                    arrival = (step + delay) % max_delay
                    target = pending_inh if inh else pending_exc
                    # Match reference sum order within each delay group. The
                    # reference sums into an empty buffer first, then adds it to
                    # the pending ring, avoiding a different rounding order.
                    if active is None:
                        if plasticity is not None:
                            weights = plasticity.weights_nS.index_select(1, rows)
                        increments = emitted.index_select(1, pre).to(graph.dtype) * weights
                        projected = current.new_zeros((batch, count))
                        projected.index_add_(1, post, increments)
                    else:
                        projected = self._project_active_group(current, active, rows, post, weights, plasticity, group)
                    target[arrival].add_(projected)
            if learner is not None:
                if self._compiled_learning is not None:
                    zero_reward = reward_mode and reward_active is not None and not reward_active[offset]
                    plasticity, delta, finite_delta, finite_change, finite_budget = self._compiled_learning.step(
                        emitted, plasticity, logical_step=step,
                        modulator=None if modulator is None else modulator[offset],
                        zero_reward=zero_reward)
                    weights_changed = not zero_reward
                    valid = valid & finite_delta & finite_change & finite_budget
                else:
                    if self._flat_history:
                        arrival, post, delta, history = _flat_history_local_step(
                            learner, emitted, plasticity, logical_step=step, dt_ms=config.dt_ms)
                    else:
                        arrival, post, delta, history = learner._local_step_unchecked(
                            emitted, plasticity, logical_step=step, dt_ms=config.dt_ms)
                    weights_changed = True
                    if reward_mode and reward_active is not None and not reward_active[offset]:
                        plasticity = learner._zero_reward_update(
                            plasticity, arrival, post, delta, history, dt_ms=config.dt_ms)
                        # Weight/budget validity is inherited from the previous
                        # checked state: the exact same tensor is returned.
                        weights_changed = False
                    elif reward_mode:
                        plasticity, finite_change, finite_budget = learner._reward_update(
                            plasticity, arrival, post, delta, history,
                            dt_ms=config.dt_ms, modulator=modulator[offset])
                        valid = valid & finite_change
                        if finite_budget is not None:
                            valid = valid & finite_budget
                    else:
                        plasticity = learner._pair_update(plasticity, arrival, post, delta, history)
                fused_validation = (self._compiled_learning is not None and
                                    self._compiled_learning.fused_validation is not None)
                # Accumulate all intermediate learner-state validity on device.
                # In-flight numerical errors cannot disappear after later clipping.
                if self._validation_mode == 'range':
                    valid = valid & (delta if fused_validation else _range_finite(delta))
                    valid = valid & _range_nonnegative(syn.excitatory_nS) & _range_nonnegative(syn.inhibitory_nS)
                else:
                    valid = valid & (delta if fused_validation else torch.isfinite(delta).all())
                    valid = valid & torch.isfinite(syn.excitatory_nS).all() & torch.isfinite(syn.inhibitory_nS).all()
                    valid = valid & (syn.excitatory_nS >= 0).all() & (syn.inhibitory_nS >= 0).all()
                if not fused_validation:
                    valid = valid & self._plasticity_valid(plasticity, weights_changed=weights_changed)
            voltages.append(neural.voltage_mV)
            adaptations.append(neural.adaptation_pA)
            spikes.append(emitted)
            excitatory.append(synaptic.excitatory_pA)
            inhibitory.append(synaptic.inhibitory_pA)

        v, w, s, exc, inh = map(torch.stack, (voltages, adaptations, spikes, excitatory, inhibitory))
        # All intermediate outer-step states and total current are checked
        # before exposing any result. Reductions stay on device until one
        # scalar decision at the chunk boundary. Output may not partially commit.
        finite = torch.stack(tuple(torch.isfinite(t).all() for t in (v, w, exc, inh, exc + inh))).all()
        return (v, w, s, exc, inh, neural, syn, pending_exc, pending_inh,
                plasticity, finite & valid)



class PreparedLearningCircuit(PreparedFixedCircuit):
    """Prepared local learning with full intermediate device-side validation.

    The static graph, indexes, neuron vectors and learner belong to this
    preparation. Every step checks finite signed eligibility, nonnegative
    arrival/post traces, individual bounds, fixed inhibition and (if enabled)
    the target budget using device reductions. One chunk-boundary decision
    rejects any invalid intermediate result, even if a later step hides it.
    For proven all-zero reward rows, eligibility still evolves while weight
    updates and budget sums are skipped. The last checked weights are
    unchanged. Disable skipping for a same-kernel diagnostic ablation.
    Experimental range validation uses mathematically equivalent dtype limits
    without skipping intermediate fields. Reference predicates remain default.
    Opt-in compiled_factored stores exactly equal source/delay arrival
    traces once per group inside each chunk. All native boundary checks and
    per-step predicates remain; non-factorable valid checkpoints reject.
    Opt-in compiled_validated returns a scalar intermediate validity flag
    instead of a full edge delta; native checkpoints and all checks remain.
    Opt-in compiled_compact_eligibility keeps only excitatory eligibility
    in the numerical chunk and preserves the native validated checkpoint.
    Eager-only flat_history uses an exact flat index into native history;
    the default remains the original advanced-indexing learner.
    Static configuration binding follows PreparedFixedCircuit, including
    the full-rehash diagnostic and exact graph guards.
    """

    def __init__(self, config, *, skip_zero_reward: bool = True, recheck_configuration=False, projection_mode='dense', validation_mode='reference', dynamics_mode='eager', learning_mode='eager', flat_history=False):
        if type(flat_history) is not bool:
            raise TypeError('flat_history must be boolean')
        if flat_history and learning_mode != 'eager':
            raise ValueError('flat history requires eager learning')
        self._flat_history = flat_history
        if learning_mode not in ('eager','compiled_whole','compiled_factored','compiled_validated','compiled_compact_eligibility'):
            raise ValueError('learning_mode must be eager, compiled_whole, compiled_factored, compiled_validated or compiled_compact_eligibility')
        if learning_mode != 'eager' and dynamics_mode == 'compiled':
            raise ValueError('compiled learning requires eager or compiled_precise dynamics')
        if validation_mode not in ('reference','range'):
            raise ValueError('validation_mode must be reference or range')
        self._validation_mode = validation_mode
        if type(skip_zero_reward) is not bool:
            raise TypeError("skip_zero_reward must be boolean")
        self._skip_zero_reward = skip_zero_reward
        if config.plasticity_parameters is None:
            raise ValueError("prepared learning circuit requires plasticity")
        self._prepare(config, recheck_configuration, projection_mode, dynamics_mode)
        self._learner = self._config.learner()
        if learning_mode != 'eager':
            self._compiled_learning = CompiledPlasticity(self._learner,self._config.dt_ms,
                factor_arrival=learning_mode=='compiled_factored',
                fused_validation=validation_mode if learning_mode in ('compiled_validated','compiled_compact_eligibility') else None,
                compact_eligibility=learning_mode=='compiled_compact_eligibility')

    def _plasticity_valid(self, state, *, weights_changed=True):
        if self._validation_mode == 'range':
            return self._plasticity_valid_range(state, weights_changed=weights_changed)
        return plasticity_valid(self._learner, state, weights_changed=weights_changed)

    def _plasticity_valid_range(self, state, *, weights_changed=True):
        return plasticity_valid(self._learner, state, weights_changed=weights_changed, validation_mode='range')

    @torch.no_grad()
    def simulate(self, current_pA, *, initial_state=None, modulator=None):
        return self._simulate(current_pA, initial_state=initial_state, modulator=modulator)
