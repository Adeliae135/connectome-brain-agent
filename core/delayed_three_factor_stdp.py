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
    An optional per-target excitatory budget scales that target's incoming
    excitatory weights proportionally if their sum exceeds the cap, only
    on nonzero modulation. This is bounded local competition, not a fitted
    firing-rate homeostasis mechanism.
    """

    def __init__(self, graph, delay_steps, parameters: ThreeFactorSTDPParameters, *,
                 excitatory_budget_nS: float | None = None):
        if not isinstance(parameters, ThreeFactorSTDPParameters):
            raise TypeError("expected ThreeFactorSTDPParameters")
        self.reward_parameters = parameters
        super().__init__(graph, delay_steps, PairSTDPParameters(
            tau_plus_ms=parameters.tau_plus_ms, tau_minus_ms=parameters.tau_minus_ms,
            a_plus=parameters.a_plus, a_minus=parameters.a_minus,
            weight_min=parameters.weight_min, weight_max=parameters.weight_max,
        ))
        self.budget = None
        if excitatory_budget_nS is not None:
            if (isinstance(excitatory_budget_nS, bool)
                    or not isinstance(excitatory_budget_nS, (int, float))
                    or not math.isfinite(excitatory_budget_nS) or excitatory_budget_nS <= 0):
                raise ValueError("excitatory budget must be finite and positive")
            if parameters.weight_min != 0:
                raise ValueError("excitatory budget requires zero lower weight bound")
            self.budget = graph.weights_nS.new_tensor(excitatory_budget_nS)
            if not torch.isfinite(self.budget) or self.budget <= 0:
                raise ValueError("excitatory budget not representable in graph dtype")
            self._validate_budget(graph.weights_nS.unsqueeze(0))

    def _incoming(self, weights):
        g = self.graph
        # Sum excitatory weights per target, separately for each batch.
        values = torch.where(g.is_inhibitory, 0., weights)
        return values.new_zeros((weights.shape[0], g.n_post)).scatter_add_(
            1, g.post_indices.expand(weights.shape[0], -1), values)

    def _budget_validity(self, weights):
        totals = self._incoming(weights)
        # A small relative tolerance accounts for floating-point reductions.
        tolerance = self.budget * (16 * torch.finfo(weights.dtype).eps)
        return torch.isfinite(totals).all() & ~(totals - self.budget > tolerance).any()

    def _validate_budget(self, weights):
        if not self._budget_validity(weights):
            raise ValueError("incoming excitatory weights exceed budget")

    def _apply_budget_unchecked(self, weights, modulator):
        g = self.graph
        totals = self._incoming(weights)
        finite = torch.isfinite(totals).all()
        safe = torch.where(totals > 0, totals, 1.)
        factors = torch.where((totals > self.budget) & (modulator[:, None] != 0),
                              self.budget / safe, 1.)
        return torch.where(g.is_inhibitory, weights,
                           weights * factors.index_select(1, g.post_indices)), finite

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
        predicates = self._pair_checkpoint_predicates(state, batch, logical_step)
        pair_valid = self._pair_checkpoint_valid(predicates)
        e = state.eligibility
        g = self.graph
        if (not torch.is_tensor(e) or e.shape != state.weights_nS.shape
                or e.device != g.device or e.dtype != g.dtype):
            # Preserve pair failure priority without evaluating malformed
            # eligibility on any device.
            if not pair_valid:
                self._raise_pair_checkpoint_invalid(predicates)
            raise ValueError("eligibility must be finite and match weight state")
        finite = torch.isfinite(e).all()
        inhibited_zero = torch.where(g.is_inhibitory, e == 0, True).all()
        valid = pair_valid & finite & inhibited_zero
        if self.budget is not None:
            valid = valid & self._budget_validity(state.weights_nS)
        # Exactly the old predicates and full budget reduction, one success
        # read. Numeric failures retain their original precedence.
        if not valid:
            if not pair_valid:
                self._raise_pair_checkpoint_invalid(predicates)
            if not finite:
                raise ValueError("eligibility must be finite and match weight state")
            if not inhibited_zero:
                raise ValueError("inhibitory eligibility must be zero")
            raise ValueError("incoming excitatory weights exceed budget")

    @torch.no_grad()
    def step(self, emitted, state, *, logical_step, dt_ms, modulator):
        g, p = self.graph, self.reward_parameters
        if (not torch.is_tensor(modulator) or modulator.shape != (emitted.shape[0],)
                or modulator.device != g.device or modulator.dtype != g.dtype
                or not torch.isfinite(modulator).all()):
            raise ValueError("modulator must be finite [batch] on graph device and dtype")
        arrival, post, delta, history = self._local_step(emitted, state, logical_step=logical_step, dt_ms=dt_ms)
        result, finite_change, finite_budget = self._reward_update(
            state, arrival, post, delta, history, dt_ms=dt_ms, modulator=modulator)
        if not finite_change:
            raise ValueError("three-factor weight update overflow")
        if finite_budget is not None and not finite_budget:
            raise ValueError("incoming excitatory sum overflow")
        self.validate(result, emitted.shape[0], logical_step + 1)
        return result

    def _eligibility_update(self, state, delta, dt_ms):
        return torch.where(self.graph.is_inhibitory, 0., state.eligibility *
                           math.exp(-dt_ms / self.reward_parameters.tau_eligibility_ms) + delta)

    def _zero_reward_update(self, state, arrival, post, delta, history, *, dt_ms):
        # Caller proved modulation is zero for every batch row at this step.
        # Traces must still evolve for future delayed reward.
        return DelayedThreeFactorSTDPState(arrival, post, state.weights_nS, history,
                                          self._eligibility_update(state, delta, dt_ms))

    def _reward_update(self, state, arrival, post, delta, history, *, dt_ms, modulator):
        g, p = self.graph, self.reward_parameters
        eligibility = self._eligibility_update(state, delta, dt_ms)
        change = p.learning_rate * modulator.unsqueeze(1) * eligibility
        finite_change = torch.isfinite(change).all()
        weights = torch.where(g.is_inhibitory, state.weights_nS,
                              (state.weights_nS + change).clamp(p.weight_min, p.weight_max))
        finite_budget = None
        if self.budget is not None:
            weights, finite_budget = self._apply_budget_unchecked(weights, modulator)
        result = DelayedThreeFactorSTDPState(arrival, post, weights, history, eligibility)
        return result, finite_change, finite_budget
