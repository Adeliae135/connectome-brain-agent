"""Opt-in bit-packed emission flags for exact four-delay fixed Metal SELL."""
from __future__ import annotations

import torch
from evaluation.metal_activity_flag_sell_circuit import MetalActivityFlagSellCircuit
from evaluation.metal_packed_group_end_flag_sell_circuit import (
    MetalPackedGroupEndFlagSellCircuit, packed_group_end_flag_shader_source,
)

# An atomic uint32 word contains flags for 32 emitted times. A current
# writer may set its bit in the same word, but arrival reads only earlier
# valid emitted bits. Dispatch boundaries order writes from prior steps.
REPLACEMENTS=(
    ("device atomic_int* active", "device atomic_uint* active", 3),
    ("    uint word0=as_type<uint>(pre[2*i]), word1=as_type<uint>(pre[2*i+1]);",
     """    uint word0=as_type<uint>(pre[2*i]), word1=as_type<uint>(pre[2*i+1]);
    int low=t-4, high=t-1, words=(steps+31)/32;
    int w0=low>=0?low/32:-1, w1=high>=0?high/32:-1;
    uint flags0=0u, flags1=0u;
    if (w0>=0 && w0<words)
        flags0=atomic_load_explicit(active+w0,memory_order_relaxed);
    if (w1==w0) flags1=flags0;
    else if (w1>=0 && w1<words)
        flags1=atomic_load_explicit(active+w1,memory_order_relaxed);""", 1),
    ("""        bool available=emitted>=0 && emitted<steps &&
            atomic_load_explicit(active+emitted,memory_order_relaxed)!=0;""",
     """        bool available=emitted>=0 && emitted<steps;
        if (available) {
            uint flags=(emitted/32==w0)?flags0:flags1;
            available=((flags>>uint(emitted&31))&1u)!=0u;
        }""", 1),
    ("    if (emitted) atomic_store_explicit(active+t,1,memory_order_relaxed);",
     "    if (emitted) atomic_fetch_or_explicit(active+t/32,1u<<uint(t&31),memory_order_relaxed);", 1),
)


def bitset_delay_flag_shader_source():
    source=packed_group_end_flag_shader_source()
    for old,new,count in REPLACEMENTS:
        if source.count(old)!=count:
            raise RuntimeError("verified packed emission flag anchor changed")
        source=source.replace(old,new)
    return source


def unpack_emission_words(words,steps):
    if type(steps) is not int or steps<=0 or words.dtype!=torch.int32 or words.ndim!=1 or words.numel()!=(steps+31)//32:
        raise ValueError("invalid packed emission flag shape")
    # Signed int32 is raw storage. The low bit after arithmetic shift is
    # identical to the unsigned bit even for bit 31 set.
    shifts=torch.arange(32,dtype=torch.int32,device=words.device)
    return ((words[:,None]>>shifts)&1).reshape(-1)[:steps].contiguous()


class MetalBitsetDelayFlagSellCircuit(MetalPackedGroupEndFlagSellCircuit):
    """Use one or two flag-word reads per four-delay arrival window."""
    @staticmethod
    def _shader_source():
        return bitset_delay_flag_shader_source()

    def _run_tensor_chunk(self,current_pA,neural,syn,pending_exc,pending_inh,
                          plasticity,*,start,modulator,reward_active):
        if self._library.flags is not None:
            raise RuntimeError("concurrent flag dispatch is unsupported")
        steps=current_pA.shape[0]
        words=torch.zeros((steps+31)//32,dtype=torch.int32,device=current_pA.device)
        self._library.flags=words
        try:
            # Skip only the original per-step activity allocation. Its
            # inherited dispatch wrapper and all original native dynamics
            # remain unchanged.
            result=super(MetalActivityFlagSellCircuit,self)._run_tensor_chunk(
                current_pA,neural,syn,pending_exc,pending_inh,plasticity,
                start=start,modulator=modulator,reward_active=reward_active)
            self.last_activity_words=words
            self.last_activity_flags=unpack_emission_words(words,steps)
            return result
        finally:
            self._library.flags=None
