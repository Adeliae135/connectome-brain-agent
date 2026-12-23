"""Prepared fixed-weight AdEx circuit with transactional chunk validation.

This opt-in reference optimization owns a detached graph copy, prepartitions
delay/polarity indexes and caches immutable neuron parameters and synaptic
decays. It does not change event semantics or support mutable plastic weights.
"""
from __future__ import annotations

from dataclasses import replace
import torch

from core.adaptive_dynamics import (
    ConductanceState, _integrate_adex_step, _integrate_conductance_step,
)
from core.heterogeneous_adex import HeterogeneousAdExNeuron
from core.heterogeneous_adex_runtime_state import HeterogeneousAdExRuntimeState
from core.heterogeneous_adex_circuit import (
    HeterogeneousCircuitConfiguration, HeterogeneousCircuitState, HeterogeneousCircuitTrace,
)
from core.sparse_connectivity import SparseConnectivity


def _copy(t):
    return t.detach().clone().contiguous()


class PreparedFixedCircuit:
    """Run identical fixed-weight dynamics with no per-step host validation.

    Static configuration is copied, validated and bound at preparation.
    Current/checkpoint are validated before execution, and all returned trace
    states/currents and the full boundary checkpoint are validated before
    publishing a chunk result. No caller tensor is changed on failure.
    """

    def __init__(self, config: HeterogeneousCircuitConfiguration):
        if config.plasticity_parameters is not None:
            raise ValueError("prepared circuit supports fixed weights only")
        g = config.connectivity
        graph = SparseConnectivity(_copy(g.pre_indices), _copy(g.post_indices),
                                   _copy(g.weights_nS), _copy(g.is_inhibitory), g.n_pre, g.n_post)
        self._config = replace(config, connectivity=graph)
        self._fingerprint = self._config.fingerprint()
        self._model = HeterogeneousAdExNeuron(config.neurons)
        self._parameters = self._model._vectors(graph.device, graph.dtype)
        p = config.conductance
        self._decay_exc = torch.exp(graph.weights_nS.new_tensor(-config.dt_ms / p.excitatory_decay_ms))
        self._decay_inh = torch.exp(graph.weights_nS.new_tensor(-config.dt_ms / p.inhibitory_decay_ms))
        # Partition once from the original stable edge order. No Boolean
        # advanced indexing or torch.any calls inside the projection loop.
        groups = {}
        polarity = graph.is_inhibitory.cpu().tolist()
        for row, delay in enumerate(config.delay_steps):
            groups.setdefault((delay, polarity[row]), []).append(row)
        self._groups = []
        for (delay, inhibitory), rows in sorted(groups.items()):
            index = torch.tensor(rows, dtype=torch.int64, device=graph.device)
            self._groups.append((delay, inhibitory, graph.pre_indices[index],
                                 graph.post_indices[index], graph.weights_nS[index]))

    @property
    def config_fingerprint(self):
        return self._fingerprint

    @torch.no_grad()
    def simulate(self, current_pA: torch.Tensor, *,
                 initial_state: HeterogeneousCircuitState | None = None) -> HeterogeneousCircuitTrace:
        config = self._config
        graph = config.connectivity
        if current_pA.ndim != 3 or min(current_pA.shape) < 1 or current_pA.shape[2] != graph.n_pre:
            raise ValueError("current must be [time, batch, ordered neuron]")
        if current_pA.device != graph.device or current_pA.dtype != graph.dtype or not torch.isfinite(current_pA).all():
            raise ValueError("current must be finite and match graph device and dtype")
        steps, batch, count = current_pA.shape
        queue_shape = config.pending_shape(batch)
        max_delay = queue_shape[0]
        if initial_state is None:
            neural = self._model.initial_state(batch, device=graph.device, dtype=graph.dtype)
            syn = ConductanceState(current_pA.new_zeros((batch, count)), current_pA.new_zeros((batch, count)))
            pending_exc = current_pA.new_zeros(queue_shape)
            pending_inh = torch.zeros_like(pending_exc)
            start = 0
        else:
            initial_state.validate(config)
            neural = initial_state.neuron.neuron
            if neural.voltage_mV.shape != (batch, count):
                raise ValueError("checkpoint batch does not match request")
            syn = initial_state.synapse
            pending_exc = _copy(initial_state.pending_excitatory_nS)
            pending_inh = _copy(initial_state.pending_inhibitory_nS)
            start = initial_state.neuron.logical_step

        voltages, adaptations, spikes, excitatory, inhibitory = [], [], [], [], []
        for offset, current in enumerate(current_pA.unbind(0)):
            step = start + offset
            slot = step % max_delay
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
            for delay, inh, pre, post, weights in self._groups:
                arrival = (step + delay) % max_delay
                target = pending_inh if inh else pending_exc
                # Match reference sum order within each delay group. The
                # reference sums into an empty buffer first, then adds it to
                # the pending ring, avoiding a different rounding order.
                increments = emitted.index_select(1, pre).to(graph.dtype) * weights
                projected = current.new_zeros((batch, count))
                projected.index_add_(1, post, increments)
                target[arrival].add_(projected)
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
        if not finite:
            raise ValueError("non-finite prepared circuit trace; chunk rejected")
        state = HeterogeneousCircuitState(
            HeterogeneousAdExRuntimeState.capture(neural, configuration=config.neurons,
                                                  logical_step=start + steps,
                                                  dt_ms=config.dt_ms, substeps=config.substeps),
            ConductanceState(_copy(syn.excitatory_nS), _copy(syn.inhibitory_nS)),
            pending_exc, pending_inh, self._fingerprint,
        )
        state.validate(config)
        return HeterogeneousCircuitTrace(v, w, s, exc, inh, state)
