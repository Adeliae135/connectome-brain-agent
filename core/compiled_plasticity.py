"""Pure arrival-timed plasticity helpers, with opt-in prepared compiler."""
from contextlib import ExitStack, contextmanager
from dataclasses import replace
import math
import torch
from core.compiled_dynamics import CompiledDynamics
from core.delayed_pair_stdp import DelayedPairSTDPState
from core.delayed_three_factor_stdp import DelayedThreeFactorSTDP, DelayedThreeFactorSTDPState


def _range_finite(t):
    # torch comparisons with NaN are false; abs(infinity) exceeds the
    # largest finite value. Works for signed zero, subnormals and empty tensors.
    return (t.abs() <= torch.finfo(t.dtype).max).all()


def _range_nonnegative(t):
    # Positive infinity fails the upper bound, negatives fail the lower
    # bound, NaN fails both. No intermediate numerical check is deferred.
    return ((t >= 0) & (t <= torch.finfo(t.dtype).max)).all()


def _range_weight_valid(weights, original, inhibitory, minimum, maximum):
    # A finite Python bound can overflow on conversion to a narrower dtype.
    # Retain the original exact predicate for such configurations instead of
    # changing its conversion/error behavior. Normal representable bounds
    # exclude NaN and either infinity without another full finite scan.
    limit = torch.finfo(weights.dtype).max
    if abs(minimum) > limit or abs(maximum) > limit:
        return torch.isfinite(weights).all() & torch.where(
            inhibitory, weights == original, (weights >= minimum) & (weights <= maximum)).all()
    inside = (weights >= minimum) & (weights <= maximum)
    # Original inhibitory strengths are finite by static graph validation.
    return torch.where(inhibitory, weights == original, inside).all()


def plasticity_valid(learner, state, *, weights_changed=True, validation_mode="reference", compact_eligibility=False):
    """Shared device-only intermediate checks for eager and compiled paths."""
    g, p = learner.graph, learner.config
    if validation_mode == "range":
        valid = _range_nonnegative(state.arrival_trace) & _range_nonnegative(state.post_trace)
        if weights_changed:
            valid = valid & _range_weight_valid(state.weights_nS, g.weights_nS, g.is_inhibitory,
                                                p.weight_min, p.weight_max)
    else:
        valid = (torch.isfinite(state.arrival_trace).all()
                 & (state.arrival_trace >= 0).all()
                 & torch.isfinite(state.post_trace).all()
                 & (state.post_trace >= 0).all())
        if weights_changed:
            valid = valid & torch.isfinite(state.weights_nS).all()
            valid = valid & torch.where(g.is_inhibitory, state.weights_nS == g.weights_nS,
                                        (state.weights_nS >= p.weight_min)
                                        & (state.weights_nS <= p.weight_max)).all()
    if isinstance(learner, DelayedThreeFactorSTDP):
        finite = _range_finite if validation_mode == "range" else lambda t: torch.isfinite(t).all()
        valid = valid & finite(state.eligibility)
        if not compact_eligibility:
            valid = valid & torch.where(g.is_inhibitory, state.eligibility == 0, True).all()
        # Compact layout has no inhibitory entries, which expand to exact
        # positive zero. Its native incoming checkpoint was validated first.
        if learner.budget is not None and weights_changed:
            totals = learner._incoming(state.weights_nS)
            tolerance = learner.budget * (16 * torch.finfo(g.dtype).eps)
            valid = valid & finite(totals) & (totals - learner.budget <= tolerance).all()
    return valid


def unpack(state):
    return (state.arrival_trace,state.post_trace,state.weights_nS,state.spike_history,
            state.eligibility if isinstance(state,DelayedThreeFactorSTDPState) else state.weights_nS.new_empty((0,)))


def pack(values,mode):
    a,p,w,h,e=values
    return DelayedPairSTDPState(a,p,w,h) if mode=="pair" else DelayedThreeFactorSTDPState(a,p,w,h,e)


def finish(learner,mode,state,arrival,post,delta,history,dt,modulator,*,fused_validation=None):
    # Same existing update methods; retain the pre-clipping finite flags.
    f=delta.new_ones((),dtype=torch.bool)
    finite_change=finite_budget=f
    if mode=="pair":
        updated=learner._pair_update(state,arrival,post,delta,history)
    elif mode.endswith("_zero"):
        updated=learner._zero_reward_update(state,arrival,post,delta,history,dt_ms=dt)
    else:
        updated,finite_change,b=learner._reward_update(state,arrival,post,delta,history,dt_ms=dt,modulator=modulator)
        if b is not None:
            finite_budget=b
    finite_delta = torch.isfinite(delta).all()
    # No full edge delta escapes the candidate kernel. Preserve the separate
    # pre-clipping checks and every intermediate state predicate.
    if fused_validation is not None:
        delta_check = _range_finite(delta) if fused_validation == "range" else finite_delta
        result = delta_check & plasticity_valid(
            learner, updated, weights_changed=not mode.endswith("_zero"),
            validation_mode=fused_validation)
    else:
        result = delta
    return (*unpack(updated),result,finite_delta,finite_change,finite_budget)


class FactoredArrivalLayout:
    """One trace per unique (presynaptic neuron, delay), not per edge.

    Native checkpoint state is unchanged. This exact representation accepts
    only bit-sign-consistent group traces; arbitrary valid per-edge histories
    may not be representable and are explicitly rejected on entry.
    """
    def __init__(self, learner):
        g = learner.graph
        sources, delays, representatives, edge_group = [], [], [], []
        keys = {}
        for edge, (pre, delay) in enumerate(zip(g.pre_indices.cpu().tolist(), learner.delays, strict=True)):
            key = (pre, delay)
            group = keys.get(key)
            if group is None:
                group = len(sources)
                keys[key] = group
                sources.append(pre)
                delays.append(delay)
                representatives.append(edge)
            edge_group.append(group)
        self.source = torch.tensor(sources, device=g.device, dtype=torch.int64)
        self.delays = torch.tensor(delays, device=g.device, dtype=torch.int64)
        self.representatives = torch.tensor(representatives, device=g.device, dtype=torch.int64)
        self.edge_group = torch.tensor(edge_group, device=g.device, dtype=torch.int64)

    def compress(self, state):
        # Called only after full native input validation. Reject unequal
        # traces, including signed zero, rather than silently averaging.
        values = state.arrival_trace.index_select(1, self.representatives)
        expanded = values.index_select(1, self.edge_group)
        if not torch.equal(expanded, state.arrival_trace) or not torch.equal(
            torch.signbit(expanded), torch.signbit(state.arrival_trace)
        ):
            raise ValueError("checkpoint arrival traces are not exactly factorable by source and delay")
        return replace(state, arrival_trace=values)

    def expand(self, state):
        return replace(state, arrival_trace=state.arrival_trace.index_select(1, self.edge_group))

    def statistics(self, batch, dtype):
        edges, groups = self.edge_group.numel(), self.source.numel()
        item = torch.tensor([], dtype=dtype).element_size()
        return {"edges": edges, "groups": groups,
                "native_arrival_bytes": batch * edges * item,
                "compact_arrival_bytes": batch * groups * item,
                "layout_index_bytes": sum(t.numel() * t.element_size() for t in
                    (self.source, self.delays, self.representatives, self.edge_group))}


def make_kernel(learner,mode,dt,*,arrival_layout=None,fused_validation=None):
    """Tensor-only candidate. Slot tensors are explicit fixed-shape inputs."""
    g,p=learner.graph,learner.config
    decay_a=math.exp(-dt/p.tau_plus_ms)
    decay_p=math.exp(-dt/p.tau_minus_ms)
    def step(emitted,arrival_trace,post_trace,weights,history,eligibility,edge_slots,write_slot,modulator):
        state=pack((arrival_trace,post_trace,weights,history,eligibility),mode)
        # Same stable edge order and old history as the independent eager
        # learner. Read before constructing fresh history; do not mutate.
        source = g.pre_indices if arrival_layout is None else arrival_layout.source
        event=history.permute(1,0,2)[:,edge_slots,source].to(g.dtype)
        post=emitted.to(g.dtype)
        a=arrival_trace*decay_a
        p_trace=post_trace*decay_p
        # Only the identical source/delay trace and arriving spike are
        # gathered to edges; edge-specific weights and eligibility remain.
        a_edge = a if arrival_layout is None else a.index_select(1, arrival_layout.edge_group)
        event_edge = event if arrival_layout is None else event.index_select(1, arrival_layout.edge_group)
        delta=(p.a_plus*a_edge*post.index_select(1,g.post_indices)
               -p.a_minus*p_trace.index_select(1,g.post_indices)*event_edge)
        new_history=history.index_copy(0,write_slot,emitted.unsqueeze(0))
        return finish(learner,mode,state,a+event,p_trace+post,delta,new_history,dt,modulator,
                      fused_validation=fused_validation)
    return step


class EligibilityLayout:
    """Native inhibited eligibility is always zero after an update.

    Keep stable excitatory indices. Only accept native checkpoints that
    can be represented exactly (including the sign of inhibited zero).
    No change to native weight, trace, history or reduction order.
    """
    def __init__(self, learner):
        self.exc=(~learner.graph.is_inhibitory).nonzero(as_tuple=True)[0]
        self.inh=learner.graph.is_inhibitory.nonzero(as_tuple=True)[0]
        self.edges=learner.graph.edge_count

    def compress(self, values):
        a,p,w,h,e=values
        if e.ndim!=2 or e.shape!=w.shape or e.shape[1]!=self.edges:
            raise ValueError("native eligibility shape mismatch")
        inhibited=e.index_select(1,self.inh)
        if not bool((inhibited==0).all() & ~torch.signbit(inhibited).any()):
            raise ValueError("inhibited eligibility is not exactly positive zero")
        return a,p,w,h,e.index_select(1,self.exc)

    def expand(self, values):
        a,p,w,h,e=values
        return a,p,w,h,torch.zeros_like(w).index_copy(1,self.exc,e)

    def sizes(self, batch, dtype):
        item=torch.empty((),dtype=dtype).element_size()
        return {"edge_count":self.edges,"excitatory_edges":self.exc.numel(),
                "full_eligibility_bytes":batch*self.edges*item,
                "compact_eligibility_bytes":batch*self.exc.numel()*item,
                "layout_index_bytes":sum(t.numel()*t.element_size() for t in (self.exc,self.inh))}


def make_compact_kernel(learner, mode, dt, layout, *, fused_validation=None):
    g,p=learner.graph,learner.reward_parameters
    da,dp,de=(math.exp(-dt/tau) for tau in (p.tau_plus_ms,p.tau_minus_ms,p.tau_eligibility_ms))
    has_inhibitory=layout.inh.numel()>0

    def step(emitted,arrival,post,weights,history,eligibility,slots,write,modulator):
        event=history.permute(1,0,2)[:,slots,g.pre_indices].to(g.dtype)
        spikes=emitted.to(g.dtype)
        a=arrival*da
        p_trace=post*dp
        # Compute the original full delta (including inhibited edges) so
        # overflow is never hidden by compact eligibility.
        delta=(p.a_plus*a*spikes.index_select(1,g.post_indices)
               -p.a_minus*p_trace.index_select(1,g.post_indices)*event)
        e=eligibility*de+delta.index_select(1,layout.exc)
        valid_change=valid_budget=delta.new_ones((),dtype=torch.bool)
        if mode.endswith("_active"):
            factor=p.learning_rate*modulator.unsqueeze(1)
            change=factor*e
            valid_change=torch.isfinite(change).all()
            if has_inhibitory:
                # The dense implementation forms change for inhibited zero
                # eligibility too: inf*0 is invalid even if weights are fixed.
                valid_change=valid_change & torch.isfinite(factor*0.).all()
            exc_weights=(weights.index_select(1,layout.exc)+change).clamp(p.weight_min,p.weight_max)
            weights=weights.index_copy(1,layout.exc,exc_weights)
            if learner.budget is not None:
                weights,valid_budget=learner._apply_budget_unchecked(weights,modulator)
        new_history=history.index_copy(0,write,emitted.unsqueeze(0))
        updated=DelayedThreeFactorSTDPState(a+event,p_trace+spikes,weights,new_history,e)
        finite_delta=torch.isfinite(delta).all()
        if fused_validation is not None:
            delta_check=_range_finite(delta) if fused_validation=="range" else finite_delta
            result=delta_check & plasticity_valid(
                learner,updated,weights_changed=not mode.endswith("_zero"),
                validation_mode=fused_validation,compact_eligibility=True)
        else:
            result=delta
        return (*unpack(updated),result,finite_delta,valid_change,valid_budget)
    return step


class CompiledPlasticity:
    """Compile pair/zero/active branches without changing validation.

    Own O(edges + delay slots) indexes, not a full delay-by-edge table.
    Caller validates state and proves any zero-reward branch.
    """
    def __init__(self,learner,dt_ms,*,factor_arrival=False,fused_validation=None,compact_eligibility=False):
        if type(factor_arrival) is not bool:
            raise TypeError('factor_arrival must be boolean')
        if fused_validation not in (None, "reference", "range"):
            raise ValueError("invalid fused validation mode")
        if factor_arrival and fused_validation is not None:
            raise ValueError("factored arrival and fused validation are independent experiments")
        self.fused_validation = fused_validation
        self.learner=learner
        self.arrival_layout = FactoredArrivalLayout(learner) if factor_arrival else None
        self.reward_mode=isinstance(learner,DelayedThreeFactorSTDP)
        if type(compact_eligibility) is not bool:
            raise TypeError("compact_eligibility must be boolean")
        if compact_eligibility and (not self.reward_mode or factor_arrival or fused_validation is None):
            raise ValueError("compact eligibility requires three-factor fused validation with native arrival")
        self.eligibility_layout=EligibilityLayout(learner) if compact_eligibility else None
        if self.reward_mode:
            prefix="competitive" if learner.budget is not None else "reward"
            modes=(prefix+"_zero",prefix+"_active")
        else:
            modes=("pair",)
        self._modes=modes
        def kernel(mode):
            if self.eligibility_layout is not None:
                return make_compact_kernel(learner,mode,dt_ms,self.eligibility_layout,
                                           fused_validation=self.fused_validation)
            return make_kernel(learner,mode,dt_ms,arrival_layout=self.arrival_layout,
                               fused_validation=self.fused_validation)
        self._kernels={m:CompiledDynamics(kernel(m),emulate_precision_casts=True) for m in modes}
        g=learner.graph
        self._delays=(torch.tensor(learner.delays,device=g.device,dtype=torch.int64)
                      if self.arrival_layout is None else self.arrival_layout.delays)
        self._write_slots=torch.arange(learner.max_delay,device=g.device,dtype=torch.int64)

    @property
    def backend_compile_calls(self):
        return {m:k.backend_compile_calls for m,k in self._kernels.items()}

    @contextmanager
    def guard(self):
        with ExitStack() as stack:
            for kernel in self._kernels.values():
                stack.enter_context(kernel.guard())
            yield

    def step(self,emitted,state,*,logical_step,modulator,zero_reward):
        mode=self._modes[0] if not self.reward_mode or zero_reward else self._modes[1]
        slot=logical_step%self.learner.max_delay
        # Independent one-element operand keeps the storage offset stable.
        write=self._write_slots[slot:slot+1].clone()
        slots=(write-self._delays).remainder(self.learner.max_delay)
        signal=state.weights_nS.new_zeros(emitted.shape[0]) if modulator is None else modulator
        result=self._kernels[mode](emitted,*unpack(state),slots,write,signal)
        return pack(result[:5],mode),result[5],result[6],result[7],result[8]
