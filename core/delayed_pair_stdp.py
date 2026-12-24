"""Arrival-timed local pair-STDP for fixed delayed recurrent connectivity."""
from __future__ import annotations

from dataclasses import dataclass
import math

import torch

from core.sparse_connectivity import SparseConnectivity
from core.synaptic_plasticity import PairSTDPParameters

MAX_PLASTICITY_ELEMENTS = 10_000_000


@dataclass(frozen=True)
class DelayedPairSTDPState:
    arrival_trace: torch.Tensor
    post_trace: torch.Tensor
    weights_nS: torch.Tensor
    spike_history: torch.Tensor


class DelayedPairSTDP:
    """Excitatory-only additive pair-STDP with edge-specific arrival traces.

    A spike emitted at t arrives at t+d. At arrival, depression uses the
    earlier postsynaptic trace; at a postsynaptic spike, potentiation uses
    earlier arrivals. Simultaneous events do not pair. Existing in-flight
    conductance increments retain their emission-time weights; updates are
    used only on future emissions. Inhibitory weights remain fixed.
    """

    def __init__(self, graph: SparseConnectivity, delay_steps: tuple[int, ...],
                 parameters: PairSTDPParameters):
        if not isinstance(parameters, PairSTDPParameters) or parameters.weight_min < 0:
            raise ValueError("plasticity requires non-negative PairSTDP weight bounds")
        if graph.n_pre != graph.n_post or len(delay_steps) != graph.edge_count or any(
            type(d) is not int or d < 1 for d in delay_steps
        ):
            raise ValueError("plasticity requires recurrent graph with positive edge delays")
        self.graph = graph
        self.delays = tuple(delay_steps)
        self.max_delay = max(delay_steps, default=1)
        self.config = parameters
        self._delay_tensor = None
        exc = graph.weights_nS[~graph.is_inhibitory]
        if torch.any(exc < parameters.weight_min) or torch.any(exc > parameters.weight_max):
            raise ValueError("initial excitatory weights outside explicit plasticity bounds")
        bounds = torch.tensor([parameters.weight_min, parameters.weight_max], device=graph.device, dtype=graph.dtype)
        if not torch.isfinite(bounds).all():
            raise ValueError("plasticity bounds are not representable in graph dtype")

    def _shapes(self, batch: int):
        if type(batch) is not int or batch < 1:
            raise ValueError("plasticity batch must be positive")
        g = self.graph
        if batch * (2 * g.edge_count + g.n_post + self.max_delay * g.n_pre) > MAX_PLASTICITY_ELEMENTS:
            raise ValueError("reference plasticity state exceeds element limit")
        return (batch, g.edge_count), (batch, g.n_post), (self.max_delay, batch, g.n_pre)

    def initial_state(self, batch: int) -> DelayedPairSTDPState:
        edges, neurons, history = self._shapes(batch)
        g = self.graph
        return DelayedPairSTDPState(
            g.weights_nS.new_zeros(edges), g.weights_nS.new_zeros(neurons),
            g.weights_nS.expand(edges).clone(), torch.zeros(history, device=g.device, dtype=torch.bool),
        )

    def _pair_checkpoint_predicates(self, state: DelayedPairSTDPState, batch: int, logical_step: int):
        if type(logical_step) is not int or logical_step < 0:
            raise ValueError("plasticity logical step must be nonnegative")
        edges, neurons, history = self._shapes(batch)
        g = self.graph
        states = ((state.arrival_trace, edges), (state.post_trace, neurons), (state.weights_nS, edges))
        for value, shape in states:
            if not torch.is_tensor(value) or value.shape != shape or value.device != g.device or value.dtype != g.dtype:
                raise ValueError("plasticity state shape, device or dtype mismatch")
        # Keep every predicate on-device until a single success decision.
        # Bad metadata must still reject before touching malformed history.
        numeric = torch.stack([torch.isfinite(value).all() & ~(value < 0).any()
                               for value, _ in states]).all()
        hist = state.spike_history
        if not torch.is_tensor(hist) or hist.shape != history or hist.device != g.device or hist.dtype != torch.bool:
            if not numeric:
                raise ValueError("plasticity state must be finite and non-negative")
            raise ValueError("plasticity spike history shape, device or dtype mismatch")
        future_clear = ~hist[logical_step:].any() if logical_step < self.max_delay else None
        inh = g.is_inhibitory
        # Boolean indexing materializes variable-length subsets and may
        # synchronize accelerators. Evaluate identical polarity predicates
        # in the native dense edge layout (unselected entries are true).
        unchanged = torch.where(inh, state.weights_nS == g.weights_nS, True).all()
        out_of_bounds = (state.weights_nS < self.config.weight_min) | (state.weights_nS > self.config.weight_max)
        bounded = torch.where(inh, True, ~out_of_bounds).all()
        return numeric, future_clear, unchanged, bounded

    @staticmethod
    def _pair_checkpoint_valid(predicates):
        numeric, future_clear, unchanged, bounded = predicates
        valid = numeric & unchanged & bounded
        if future_clear is not None:
            valid = valid & future_clear
        return valid

    @staticmethod
    def _raise_pair_checkpoint_invalid(predicates):
        # Failure-only reads preserve the original rejection ordering.
        numeric, future_clear, unchanged, bounded = predicates
        if not numeric:
            raise ValueError("plasticity state must be finite and non-negative")
        if future_clear is not None and not future_clear:
            raise ValueError("plasticity history contains future spikes")
        if not unchanged:
            raise ValueError("inhibitory plasticity weights must remain unchanged")
        raise ValueError("learned excitatory weights outside explicit bounds")

    def validate(self, state: DelayedPairSTDPState, batch: int, logical_step: int):
        predicates = self._pair_checkpoint_predicates(state, batch, logical_step)
        if not self._pair_checkpoint_valid(predicates):
            self._raise_pair_checkpoint_invalid(predicates)

    def _local_step(self, emitted: torch.Tensor, state: DelayedPairSTDPState, *, logical_step: int,
                    dt_ms: float):
        if emitted.ndim != 2 or emitted.shape[1] != self.graph.n_pre or emitted.dtype != torch.bool or emitted.device != self.graph.device:
            raise ValueError("emitted spikes must match ordered [batch, neuron] boolean state")
        if not math.isfinite(dt_ms) or dt_ms <= 0:
            raise ValueError("dt_ms must be positive and finite")
        self.validate(state, emitted.shape[0], logical_step)
        return self._local_step_unchecked(emitted, state, logical_step=logical_step, dt_ms=dt_ms)

    def _local_step_unchecked(self, emitted, state, *, logical_step, dt_ms):
        # Internal shared kernel. Caller validates the input and outputs.
        g, p = self.graph, self.config
        if self._delay_tensor is None:
            self._delay_tensor = torch.tensor(self.delays, device=g.device, dtype=torch.int64)
        slots = (logical_step % self.max_delay - self._delay_tensor).remainder(self.max_delay)
        arrivals = state.spike_history.permute(1, 0, 2)[:, slots, g.pre_indices]
        event = arrivals.to(g.dtype)
        post = emitted.to(g.dtype)
        arrival_trace = state.arrival_trace * math.exp(-dt_ms / p.tau_plus_ms)
        post_trace = state.post_trace * math.exp(-dt_ms / p.tau_minus_ms)
        delta = (p.a_plus * arrival_trace * post.index_select(1, g.post_indices)
                 - p.a_minus * post_trace.index_select(1, g.post_indices) * event)
        history = state.spike_history.clone()
        history[logical_step % self.max_delay] = emitted
        return arrival_trace + event, post_trace + post, delta, history

    def step(self, emitted: torch.Tensor, state: DelayedPairSTDPState, *, logical_step: int,
             dt_ms: float) -> DelayedPairSTDPState:
        arrival, post, delta, history = self._local_step(emitted, state, logical_step=logical_step, dt_ms=dt_ms)
        return self._pair_update(state, arrival, post, delta, history)

    def _pair_update(self, state, arrival, post, delta, history):
        p = self.config
        weights = torch.where(self.graph.is_inhibitory, state.weights_nS,
                              (state.weights_nS + delta).clamp(p.weight_min, p.weight_max))
        return DelayedPairSTDPState(arrival, post, weights, history)
