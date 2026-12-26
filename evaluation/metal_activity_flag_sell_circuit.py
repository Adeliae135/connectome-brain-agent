"""Exact optional empty-emission-group bypass for fixed native Metal SELL."""
from __future__ import annotations

import torch
from evaluation.metal_single_pass_sell_circuit import (
    MetalSinglePassSellCircuit, single_pass_shader_source,
)

# Explicit anchor replacements; all active paths and state checks unchanged.
REPLACEMENTS = (
    ("const device float* seed, int n, int rings, int slots, int steps,",
     "const device float* seed, device atomic_int* active, int n, int rings, int slots, int steps,",1),
    ("            available=emitted>=0 && emitted<steps;",
     """            available=emitted>=0 && emitted<steps &&
                atomic_load_explicit(active+emitted,memory_order_relaxed)!=0;""",1),
    ("constant int* time_step [[buffer(13)]],",
     "constant int* time_step [[buffer(13)]],\n    device atomic_int* active [[buffer(14)]],",1),
    ("arrivals(ptr,pre,key,weights,spikes,seed,n,rings,start,steps,t,i)",
     "arrivals(ptr,pre,key,weights,spikes,seed,active,n,rings,start,steps,t,i)",2),
    ("    spikes[offset]=uchar(emitted);",
     "    spikes[offset]=uchar(emitted);\n    if (emitted) atomic_store_explicit(active+t,1,memory_order_relaxed);",1),
    ("constant int* shape [[buffer(7)]],",
     "constant int* shape [[buffer(7)]],\n    device atomic_int* active [[buffer(8)]],",1),
)


def activity_flag_shader_source():
    source=single_pass_shader_source()
    for old,new,count in REPLACEMENTS:
        if source.count(old)!=count:
            raise RuntimeError("verified fixed SELL shader activity anchor changed")
        source=source.replace(old,new)
    return source


class _FlagDispatch:
    """Attach the private chunk's flags to the two unchanged launch sites."""
    def __init__(self, library):
        self._step=library.adex_step
        self._pending=library.pending_after
        self.flags=None

    def adex_step(self,*args,**kwargs):
        if self.flags is None:
            raise RuntimeError("activity flags not bound")
        return self._step(*args,self.flags,**kwargs)

    def pending_after(self,*args,**kwargs):
        if self.flags is None:
            raise RuntimeError("activity flags not bound")
        return self._pending(*args,self.flags,**kwargs)


class MetalActivityFlagSellCircuit(MetalSinglePassSellCircuit):
    """Opt-in fixed-weight only; canonical graph/state and outputs unchanged."""
    @staticmethod
    def _shader_source():
        return activity_flag_shader_source()

    def __init__(self,config):
        if not 1<=config.max_delay<=8:
            raise ValueError("activity flag candidate requires 1..8 delay steps")
        super().__init__(config)
        self._library=_FlagDispatch(self._library)
        self.last_activity_flags=None

    def _run_tensor_chunk(self,current_pA,neural,syn,pending_exc,pending_inh,
                          plasticity,*,start,modulator,reward_active):
        if self._library.flags is not None:
            raise RuntimeError("concurrent flag dispatch is unsupported")
        flags=torch.zeros(current_pA.shape[0],dtype=torch.int32,device=current_pA.device)
        self._library.flags=flags
        try:
            result=super()._run_tensor_chunk(current_pA,neural,syn,pending_exc,
                pending_inh,plasticity,start=start,modulator=modulator,reward_active=reward_active)
            self.last_activity_flags=flags
            return result
        finally:
            self._library.flags=None
