"""Opt-in exact block-local weight palettes for fixed Metal SELL."""
from __future__ import annotations

import torch
from evaluation.metal_packed_group_end_flag_sell_circuit import packed_group_end_sell_layout
from evaluation.metal_intrinsic_dictionary_sell_circuit import (
    MetalIntrinsicDictionarySellCircuit, intrinsic_dictionary_sell_shader_source,
)
from evaluation.metal_wide_weight_palette_dictionary_sell_circuit import exact_wide_weight_palette
from evaluation.metal_weight_palette_dictionary_sell_circuit import SOURCE_MASK

REPLACEMENTS=(
    ("    int base=ptr[i/32], lane=i%32, rank=0;",
     "    int block=i/32, base=ptr[block], lane=i%32, rank=0;\n    int palette_base=ptr[(n+31)/32+1+block];"),
    ("                int source=key[address]&1048575;",
     "                uint packed=as_type<uint>(key[address]);\n                int source=int(packed&1048575u);"),
    ("if (event!=0) sum=sum+float(event)*weights[address];",
     "if (event!=0) sum=sum+float(event)*weights[palette_base+(packed>>20)];"),
)


def block_weight_palette_dictionary_shader_source():
    source=intrinsic_dictionary_sell_shader_source()
    for old,new in REPLACEMENTS:
        if source.count(old)!=1:
            raise RuntimeError("verified block palette source anchor changed")
        source=source.replace(old,new)
    return source


def block_weight_palette_layout(ptr,keys,weights,n):
    if type(n) is not int or not 1<=n<=2**20:
        raise ValueError("invalid block palette target count")
    blocks=(n+31)//32
    if (ptr.dtype!=torch.int32 or ptr.shape!=(blocks+1,) or keys.dtype!=torch.int32
        or weights.dtype!=torch.float32 or keys.ndim!=1 or keys.shape!=weights.shape
        or ptr.device!=keys.device or keys.device!=weights.device):
        raise ValueError("invalid block palette layout")
    p=ptr.cpu().contiguous(); k=keys.cpu().contiguous(); w=weights.cpu().contiguous()
    ends=p.tolist()
    if (ends[0]!=0 or any(a>b or a<0 or a%32 for a,b in zip(ends,ends[1:]))
        or ends[-1]%32 or ends[-1]<=0 or ends[-1]!=k.numel()):
        raise ValueError("invalid or empty SELL block pointer")
    palettes=[]; offsets=[0]; result=torch.empty_like(k)
    for a,b in zip(ends,ends[1:]):
        if a==b:
            offsets.append(offsets[-1]);continue
        # Original layout has <=255 actual edges per row, with padding.
        if b-a>32*255:
            raise ValueError("block palette padded rank bound")
        packed,local=exact_wide_weight_palette(k[a:b],w[a:b])
        result[a:b]=packed
        palettes.append(local)
        offsets.append(offsets[-1]+local.numel())
        if offsets[-1]>=2**31:
            raise ValueError("block palette offset exceeds int32")
    dictionary=torch.cat(palettes).contiguous()
    if dictionary.numel()!=offsets[-1]:
        raise RuntimeError("block palette concatenation mismatch")
    # Revalidate the global concatenated lookup against each original
    # padded weight and low source bits; no approximate mapping.
    for block,(a,b) in enumerate(zip(ends,ends[1:])):
        if a==b:continue
        raw=result[a:b].long()&0xffffffff
        ids=raw>>20
        if not bool((ids<offsets[block+1]-offsets[block]).all()):
            raise RuntimeError("block palette ID out of range")
        if not torch.equal(raw&SOURCE_MASK,k[a:b].long()&SOURCE_MASK):
            raise RuntimeError("block palette source IDs differ")
        if not torch.equal(dictionary[offsets[block]+ids].view(torch.int32),w[a:b].view(torch.int32)):
            raise RuntimeError("block palette bit reconstruction differs")
    # The extra block+1 offsets are placed after the original pointer.
    packed_ptr=torch.cat((p,torch.tensor(offsets,dtype=torch.int32))).contiguous()
    return tuple(x.to(keys.device).contiguous() for x in (packed_ptr,result,dictionary))


def block_palette_sell_layout(graph,delays,max_delay):
    ptr,ranks,keys,weights=packed_group_end_sell_layout(graph,delays,max_delay)
    p,k,w=block_weight_palette_layout(ptr,keys,weights,graph.n_post)
    return p,ranks,k,w


class MetalBlockWeightPaletteDictionarySellCircuit(MetalIntrinsicDictionarySellCircuit):
    """Exact local <=4096 weight bits per 32-target SELL block."""
    @staticmethod
    def _shader_source():
        return block_weight_palette_dictionary_shader_source()

    @staticmethod
    def _make_incoming_layout(graph,delays,max_delay):
        return block_palette_sell_layout(graph,delays,max_delay)
