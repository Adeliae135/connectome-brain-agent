"""Opt-in exact 12-bit weight palette IDs for fixed packed Metal SELL."""
from __future__ import annotations

import torch
from evaluation.metal_packed_group_end_flag_sell_circuit import packed_group_end_sell_layout
from evaluation.metal_intrinsic_dictionary_sell_circuit import (
    MetalIntrinsicDictionarySellCircuit, intrinsic_dictionary_sell_shader_source,
)
from evaluation.metal_weight_palette_dictionary_sell_circuit import SOURCE_MASK

REPLACEMENTS=(
    ("                int source=key[address]&1048575;",
     "                uint packed=as_type<uint>(key[address]);\n                int source=int(packed&1048575u);"),
    ("if (event!=0) sum=sum+float(event)*weights[address];",
     "if (event!=0) sum=sum+float(event)*weights[packed>>20];"),
)


def wide_weight_palette_dictionary_shader_source():
    source=intrinsic_dictionary_sell_shader_source()
    for old,new in REPLACEMENTS:
        if source.count(old)!=1:
            raise RuntimeError("verified packed weight lookup anchor changed")
        source=source.replace(old,new)
    return source


def exact_wide_weight_palette(keys,weights):
    if (keys.dtype!=torch.int32 or weights.dtype!=torch.float32 or keys.ndim!=1
        or weights.ndim!=1 or keys.shape!=weights.shape or keys.numel()<1
        or keys.device!=weights.device):
        raise ValueError("invalid packed key/weight palette vectors")
    k=keys.cpu().contiguous()
    w=weights.cpu().contiguous()
    if not bool(((k>=0)&((k>>20)<=7)).all()):
        raise ValueError("palette requires existing four-delay group keys")
    if not bool((torch.isfinite(w)&(w>=0)).all()):
        raise ValueError("palette weights must be finite and nonnegative")
    bits=w.view(torch.int32)
    dictionary,ids=torch.unique(bits,sorted=True,return_inverse=True)
    if not 1<=dictionary.numel()<=4096:
        raise ValueError("weight palette exceeds exact twelve-bit ID domain")
    if not bool(((ids>=0)&(ids<dictionary.numel())).all()):
        raise RuntimeError("weight palette ID out of bounds")
    raw=(ids<<20)|(k.long()&SOURCE_MASK)
    # Explicit signed representation for all 32 raw bits.
    new=torch.where(raw>=2**31,raw-2**32,raw).to(torch.int32).contiguous()
    decoded=new.to(torch.int64)&0xffffffff
    if not torch.equal(decoded&SOURCE_MASK,k.long()&SOURCE_MASK):
        raise RuntimeError("packed palette source IDs differ")
    if not torch.equal(dictionary.index_select(0,decoded>>20),bits):
        raise RuntimeError("palette FP32 bit reconstruction failed")
    return new.to(keys.device).contiguous(),dictionary.view(torch.float32).to(weights.device).contiguous()


def wide_weight_palette_sell_layout(graph,delays,max_delay):
    ptr,ranks,keys,weights=packed_group_end_sell_layout(graph,delays,max_delay)
    packed,palette=exact_wide_weight_palette(keys,weights)
    return ptr,ranks,packed,palette


class MetalWideWeightPaletteDictionarySellCircuit(MetalIntrinsicDictionarySellCircuit):
    """Exact <=4096 padded-slot FP32 values, same canonical state."""
    @staticmethod
    def _shader_source():
        return wide_weight_palette_dictionary_shader_source()

    @staticmethod
    def _make_incoming_layout(graph,delays,max_delay):
        return wide_weight_palette_sell_layout(graph,delays,max_delay)
