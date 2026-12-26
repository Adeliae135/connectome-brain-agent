"""Opt-in exact 16-bit source and byte local weight ID planes for fixed Metal."""
from __future__ import annotations

import sys
import torch
from evaluation.metal_block_weight_palette_dictionary_sell_circuit import (
    MetalBlockWeightPaletteDictionarySellCircuit, block_weight_palette_dictionary_shader_source,
    block_palette_sell_layout, SOURCE_MASK,
)

REPLACEMENTS=(
    ("const device int* key", "const device uchar* key", 3),
    ("    int palette_base=ptr[(n+31)/32+1+block];",
     """    int palette_base=ptr[(n+31)/32+1+block];
    int slot_count=ptr[(n+31)/32];
    const device ushort* source_keys=reinterpret_cast<const device ushort*>(key);
    const device uchar* palette_ids=key+2*slot_count;""",1),
    ("""                uint packed=as_type<uint>(key[address]);
                int source=int(packed&1048575u);""",
     "                int source=int(source_keys[address]);",1),
    ("if (event!=0) sum=sum+float(event)*weights[palette_base+(packed>>20)];",
     "if (event!=0) sum=sum+float(event)*weights[palette_base+uint(palette_ids[address])];",1),
)


def split_palette_key_shader_source():
    source=block_weight_palette_dictionary_shader_source()
    for old,new,count in REPLACEMENTS:
        if source.count(old)!=count:
            raise RuntimeError("verified split key source anchor changed")
        source=source.replace(old,new)
    return source


def split_palette_keys(keys,n_pre):
    if (type(n_pre) is not int or not 1<=n_pre<=65536 or keys.dtype!=torch.int32
        or keys.ndim!=1 or not 1<=keys.numel()<2**29 or sys.byteorder!="little"):
        raise ValueError("split palette requires little-endian int32 keys and <=65536 sources")
    raw=keys.cpu().contiguous().long()&0xffffffff
    sources=raw&SOURCE_MASK
    ids=raw>>20
    if not bool(((sources<n_pre)&(ids<=255)).all()):
        raise ValueError("split palette source or byte ID out of range")
    signed=torch.where(sources>=32768,sources-65536,sources).to(torch.int16).contiguous()
    packed=torch.cat((signed.view(torch.uint8),ids.to(torch.uint8))).contiguous()
    count=keys.numel()
    dec_sources=packed[:2*count].view(torch.int16).long()&65535
    dec_ids=packed[2*count:].long()
    if not torch.equal((dec_ids<<20)|dec_sources,raw):
        raise RuntimeError("split palette key bit reconstruction failed")
    if packed.numel()!=3*count or packed.storage_offset()!=0:
        raise RuntimeError("split palette key storage mismatch")
    return packed.to(keys.device).contiguous()


def split_palette_sell_layout(graph,delays,max_delay):
    if graph.n_pre>65536:
        raise ValueError("split palette source domain exceeds 16 bits")
    p,r,k,w=block_palette_sell_layout(graph,delays,max_delay)
    return p,r,split_palette_keys(k,graph.n_pre),w


class MetalSplitPaletteKeySellCircuit(MetalBlockWeightPaletteDictionarySellCircuit):
    """Exact source and palette ID planes; no graph or default change."""
    @staticmethod
    def _shader_source():
        return split_palette_key_shader_source()

    @staticmethod
    def _make_incoming_layout(graph,delays,max_delay):
        return split_palette_sell_layout(graph,delays,max_delay)
