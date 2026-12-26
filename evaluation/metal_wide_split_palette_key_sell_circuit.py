"""Exact 24-bit split keys across checked source/ID bit partitions."""
from __future__ import annotations

import sys
import torch

from evaluation.metal_block_weight_palette_dictionary_sell_circuit import (
    MetalBlockWeightPaletteDictionarySellCircuit, block_palette_sell_layout,
)
from evaluation.metal_split_palette_key_sell_circuit import (
    split_palette_key_shader_source, SOURCE_MASK,
)

REPLACEMENTS=(
    ("    const device uchar* palette_ids=key+2*slot_count;",
     """    const device uchar* palette_ids=key+2*slot_count;
    // Source uses 16..20 bits, the rest of the upper byte holds local ID.
    uint high_bits=n<=65536?0u:n<=131072?1u:n<=262144?2u:n<=524288?3u:4u;
    uint high_mask=(1u<<high_bits)-1u;""",1),
    ("                int source=int(source_keys[address]);",
     """                uint upper=uint(palette_ids[address]);
                int source=int(uint(source_keys[address])|((upper&high_mask)<<16));""",1),
    ("weights[palette_base+uint(palette_ids[address])]",
     "weights[palette_base+(upper>>high_bits)]",1),
)


def wide_split_palette_key_shader_source():
    source=split_palette_key_shader_source()
    for old,new,count in REPLACEMENTS:
        if source.count(old)!=count:
            raise RuntimeError("verified wide split shader anchor changed")
        source=source.replace(old,new)
    return source


def source_high_bits(n):
    if type(n) is not int or not 1<=n<=2**20:
        raise ValueError("wide split source domain requires 1..1048576 neurons")
    return max(0,(n-1).bit_length()-16)


def wide_split_palette_keys(keys,n_pre):
    high=source_high_bits(n_pre)
    if (keys.dtype!=torch.int32 or keys.ndim!=1 or not 1<=keys.numel()<2**29
            or sys.byteorder!="little"):
        raise ValueError("wide split requires little-endian int32 keys")
    raw=keys.cpu().contiguous().long()&0xffffffff
    sources=raw&SOURCE_MASK
    ids=raw>>20
    if not bool(((sources<n_pre)&(ids<(1<<(8-high)))).all()):
        raise ValueError("wide split source or local ID out of range")
    low=sources&65535
    signed=torch.where(low>=32768,low-65536,low).to(torch.int16).contiguous()
    upper=((ids<<high)|(sources>>16)).to(torch.uint8)
    packed=torch.cat((signed.view(torch.uint8),upper)).contiguous()
    count=keys.numel()
    u=packed[2*count:].long()
    restored_source=(packed[:2*count].view(torch.int16).long()&65535)|((u&((1<<high)-1))<<16)
    if not torch.equal(((u>>high)<<20)|restored_source,raw):
        raise RuntimeError("wide split exact key bit reconstruction failed")
    if packed.numel()!=3*count or packed.storage_offset()!=0:
        raise RuntimeError("wide split key storage mismatch")
    return packed.to(keys.device).contiguous()


def planned_sell_slots(graph):
    """Exact graph-dependent padded-slot bound before layout allocation."""
    n=graph.n_post
    if type(n) is not int or not 1<=n<=2**20 or graph.n_pre!=n or not 1<=graph.edge_count<2**31:
        raise ValueError("bounded SELL layout requires recurrent nonempty graph")
    target=graph.post_indices.cpu().long()
    if target.numel()!=graph.edge_count or not bool(((target>=0)&(target<n)).all()):
        raise ValueError("bounded SELL target domain mismatch")
    degree=torch.bincount(target,minlength=n)
    padded=torch.zeros(((n+31)//32)*32,dtype=torch.int64)
    padded[:n]=degree
    maximum=padded.reshape(-1,32).amax(1)
    if not bool((maximum<=255).all()):
        raise ValueError("bounded packed rank exceeds 255")
    slots=int(maximum.sum())*32
    if not graph.edge_count<=slots<2**29:
        raise ValueError("bounded split slot count outside checked domain")
    return slots


class MetalWideSplitPaletteKeySellCircuit(MetalBlockWeightPaletteDictionarySellCircuit):
    """Exact 24-bit key for 16..20 source bits and remaining local ID bits."""
    @staticmethod
    def _shader_source():
        return wide_split_palette_key_shader_source()

    @staticmethod
    def _make_incoming_layout(graph,delays,max_delay):
        slots=planned_sell_slots(graph)
        p,r,k,w=block_palette_sell_layout(graph,delays,max_delay)
        if k.numel()!=slots:
            raise RuntimeError("actual padded slots do not match pre-allocation graph bound")
        return p,r,wide_split_palette_keys(k,graph.n_pre),w
