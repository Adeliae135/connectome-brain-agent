"""Arrival-timed eligibility and explicit signed reward on recurrent edges."""
from dataclasses import dataclass
import math

import torch

from core.delayed_pair_stdp import DelayedPairSTDP, DelayedPairSTDPState, MAX_PLASTICITY_ELEMENTS
from core.eligibility_traces import ThreeFactorSTDPParameters
from core.synaptic_plasticity import PairSTDPParameters


@dataclass(frozen=True)
class DelayedThreeFactorSTDPState(DelayedPairSTDPState):
    eligibility: torch.Tensor


class DelayedThreeFactorSTDP(DelayedPairSTDP):
    """Reuse the delayed pair rule's arrival semantics, but gate updates.

    e[t] = exp(-dt/tau_e) * e[t-1] + local_pair_delta[t]
    w[t+1] = clip(w[t] + learning_rate * reward[t] * e[t])
    The same-step reward sees the new eligibility. Eligibility is signed and
    is not cleared by reward. Inhibitory edges get neither eligibility nor
    weight updates. A caller provides one reward per batch item per step.
    """

    def __init__(self, graph, delay_steps, parameters: ThreeFactorSTDPParameters):
        if not isinstance(parameters, ThreeFactorSTDPParameters):
            raise TypeError("expected ThreeFactorSTDPParameters")
        self.reward_parameters = parameters
        super().__init__(graph, delay_steps, PairSTDPParameters(
            tau_plus_ms=parameters.tau_plus_ms, tau_minus_ms=parameters.tau_minus_ms,
            a_plus=parameters.a_plus, a_minus=parameters.a_minus,
            weight_min=parameters.weight_min, weight_max=parameters.weight_max,
        ))

    def _shapes(self, batch):
        shapes = super()._shapes(batch)
        g = self.graph
        if batch * (3 * g.edge_count + g.n_post + self.max_delay * g.n_pre) > MAX_PLASTICITY_ELEMENTS:
            raise ValueError("reference eligibility state exceeds element limit")
        return shapes

    def initial_state(self, batch):
        s = super().initial_state(batch)
        return DelayedThreeFactorSTDPState(s.arrival_trace, s.post_trace, s.weights_nS,
                                          s.spike_history, torch.zeros_like(s.weights_nS))

    def validate(self, state, batch, logical_step):
        if not isinstance(state, DelayedThreeFactorSTDPState):
            raise ValueError("three-factor checkpoint missing eligibility")
        super().validate(state, batch, logical_step)
        e = state.eligibility
        g = self.graph
        if (not torch.is_tensor(e) or e.shape != state.weights_nS.shape
                or e.device != g.device or e.dtype != g.dtype or not torch.isfinite(e).all()):
            raise ValueError("eligibility must be finite and match weight state")
        if torch.any(e[:, g.is_inhibitory] != 0):
            raise ValueError("inhibitory eligibility must be zero")

    @torch.no_grad()
    def step(self, emitted, state, *, logical_step, dt_ms, modulator):
        g, p = self.graph, self.reward_parameters
        if (not torch.is_tensor(modulator) or modulator.shape != (emitted.shape[0],)
                or modulator.device != g.device or modulator.dtype != g.dtype
                or not torch.isfinite(modulator).all()):
            raise ValueError("modulator must be finite [batch] on graph device and dtype")
        arrival, post, delta, history = self._local_step(emitted, state, logical_step=logical_step, dt_ms=dt_ms)
        eligibility = torch.where(g.is_inhibitory, 0., state.eligibility *
                                  math.exp(-dt_ms / p.tau_eligibility_ms) + delta)
        change = p.learning_rate * modulator.unsqueeze(1) * eligibility
        if not torch.isfinite(change).all():
            raise ValueError("three-factor weight update overflow")
        weights = torch.where(g.is_inhibitory, state.weights_nS,
                              (state.weights_nS + change).clamp(p.weight_min, p.weight_max))
        result = DelayedThreeFactorSTDPState(arrival, post, weights, history, eligibility)
        self.validate(result, emitted.shape[0], logical_step + 1)
        return result
