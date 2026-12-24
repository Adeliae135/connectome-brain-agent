"""Pure arrival-timed plasticity helpers, with opt-in prepared compiler."""
from contextlib import ExitStack, contextmanager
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


def make_kernel(learner,mode,dt):
    """Tensor-only candidate. Slot tensors are explicit fixed-shape inputs."""
    g,p=learner.graph,learner.config
    decay_a=math.exp(-dt/p.tau_plus_ms)
    decay_p=math.exp(-dt/p.tau_minus_ms)
    def step(emitted,arrival_trace,post_trace,weights,history,eligibility,edge_slots,write_slot,modulator):
        state=pack((arrival_trace,post_trace,weights,history,eligibility),mode)
        # Same stable edge order and old history as the independent eager
        # learner. Read before constructing fresh history; do not mutate.
        event=history.permute(1,0,2)[:,edge_slots,g.pre_indices].to(g.dtype)
        post=emitted.to(g.dtype)
        a=arrival_trace*decay_a
        p_trace=post_trace*decay_p
        delta=(p.a_plus*a*post.index_select(1,g.post_indices)
               -p.a_minus*p_trace.index_select(1,g.post_indices)*event)
        new_history=history.index_copy(0,write_slot,emitted.unsqueeze(0))
        return finish(learner,mode,state,a+event,p_trace+post,delta,new_history,dt,modulator)
    return step


class CompiledPlasticity:
    """Compile pair/zero/active branches without changing validation.

    Own O(edges + delay slots) indexes, not a full delay-by-edge table.
    Caller validates state and proves any zero-reward branch.
    """
    def __init__(self,learner,dt_ms):
        self.learner=learner
        self.reward_mode=isinstance(learner,DelayedThreeFactorSTDP)
        if self.reward_mode:
            prefix="competitive" if learner.budget is not None else "reward"
            modes=(prefix+"_zero",prefix+"_active")
        else:
            modes=("pair",)
        self._modes=modes
        self._kernels={m:CompiledDynamics(make_kernel(learner,m,dt_ms),emulate_precision_casts=True)
                       for m in modes}
        g=learner.graph
        self._delays=torch.tensor(learner.delays,device=g.device,dtype=torch.int64)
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
