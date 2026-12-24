"""Pure arrival-timed plasticity helpers, with opt-in prepared compiler."""
from contextlib import ExitStack, contextmanager
from dataclasses import replace
import math
import torch
from core.compiled_dynamics import CompiledDynamics
from core.delayed_pair_stdp import DelayedPairSTDPState
from core.delayed_three_factor_stdp import DelayedThreeFactorSTDP, DelayedThreeFactorSTDPState


def unpack(state):
    return (state.arrival_trace,state.post_trace,state.weights_nS,state.spike_history,
            state.eligibility if isinstance(state,DelayedThreeFactorSTDPState) else state.weights_nS.new_empty((0,)))


def pack(values,mode):
    a,p,w,h,e=values
    return DelayedPairSTDPState(a,p,w,h) if mode=="pair" else DelayedThreeFactorSTDPState(a,p,w,h,e)


def finish(learner,mode,state,arrival,post,delta,history,dt,modulator):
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
    return (*unpack(updated),delta,torch.isfinite(delta).all(),finite_change,finite_budget)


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


def make_kernel(learner,mode,dt,*,arrival_layout=None):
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
        return finish(learner,mode,state,a+event,p_trace+post,delta,new_history,dt,modulator)
    return step


class CompiledPlasticity:
    """Compile pair/zero/active branches without changing validation.

    Own O(edges + delay slots) indexes, not a full delay-by-edge table.
    Caller validates state and proves any zero-reward branch.
    """
    def __init__(self,learner,dt_ms,*,factor_arrival=False):
        if type(factor_arrival) is not bool:
            raise TypeError('factor_arrival must be boolean')
        self.learner=learner
        self.arrival_layout = FactoredArrivalLayout(learner) if factor_arrival else None
        self.reward_mode=isinstance(learner,DelayedThreeFactorSTDP)
        if self.reward_mode:
            prefix="competitive" if learner.budget is not None else "reward"
            modes=(prefix+"_zero",prefix+"_active")
        else:
            modes=("pair",)
        self._modes=modes
        self._kernels={m:CompiledDynamics(make_kernel(learner,m,dt_ms,arrival_layout=self.arrival_layout),emulate_precision_casts=True)
                       for m in modes}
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
