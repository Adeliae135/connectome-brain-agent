"""Opt-in lossless eight-byte packed group-end table for fixed Metal SELL."""
from __future__ import annotations

import torch
from evaluation.metal_sell_circuit import sell_layout
from evaluation.metal_group_end_flag_sell_circuit import (
    MetalGroupEndFlagSellCircuit, group_end_ranks, group_end_flag_shader_source,
)

OLD=r"""    int base=ptr[i/32], lane=i%32, rank=0;
    for (int k=0;k<2*rings;++k) {
        int end=pre[i*(2*rings)+k];"""
NEW=r"""    int base=ptr[i/32], lane=i%32, rank=0;
    uint word0=as_type<uint>(pre[2*i]), word1=as_type<uint>(pre[2*i+1]);
    for (int k=0;k<2*rings;++k) {
        uint word=(k<4)?word0:word1;
        int end=int((word>>uint((k&3)*8))&255u);"""


def packed_group_end_flag_shader_source():
    s=group_end_flag_shader_source()
    if s.count(OLD)!=1:
        raise RuntimeError("verified group-end lookup anchor changed")
    return s.replace(OLD,NEW)


def unpack_group_end_ranks(words):
    if words.dtype!=torch.int32 or words.ndim!=2 or words.shape[1]!=2:
        raise ValueError("packed group ends require two int32 words per row")
    # int32 stores raw bit patterns; this conversion avoids sign-extension.
    parts=words.to(torch.int64)&0xffffffff
    shifts=torch.arange(4,dtype=torch.int64,device=words.device)*8
    return ((parts.unsqueeze(-1)>>shifts)&255).reshape(-1,8).to(torch.int32)


def pack_group_end_ranks(ends):
    if ends.dtype!=torch.int32 or ends.ndim!=2 or ends.shape[1]!=8:
        raise ValueError("packed group ends require eight int32 ranks per row")
    if not bool(((ends>=0)&(ends<=255)).all()):
        raise ValueError("group end rank exceeds unsigned byte domain")
    if not bool((ends[:,1:]>=ends[:,:-1]).all()):
        raise ValueError("group end ranks must be nondecreasing")
    shifts=torch.arange(4,dtype=torch.int64,device=ends.device)*8
    words=(ends.to(torch.int64).reshape(-1,2,4)<<shifts).sum(-1)
    # Explicit conversion to a signed storage representation, no numeric
    # overflow or precision change in the decoded unsigned byte ranks.
    packed=torch.where(words>=2**31,words-2**32,words).to(torch.int32).contiguous()
    if not torch.equal(unpack_group_end_ranks(packed),ends):
        raise RuntimeError("packed rank round-trip mismatch")
    return packed


def packed_group_end_sell_layout(graph,delays,max_delay):
    if type(max_delay) is not int or max_delay!=4:
        raise ValueError("packed group end table requires exactly four delay steps")
    ptr,degree,keys,weights=sell_layout(graph,delays,max_delay)
    ends=group_end_ranks(graph,delays,max_delay)
    if not torch.equal(ends[:,-1],degree.cpu()):
        raise AssertionError("group ranks must exactly cover every original SELL row")
    packed=pack_group_end_ranks(ends)
    if packed.numel()*packed.element_size()!=graph.n_post*8:
        raise AssertionError("unexpected packed group rank storage")
    return ptr,packed.reshape(-1).to(graph.device).contiguous(),keys,weights


class MetalPackedGroupEndFlagSellCircuit(MetalGroupEndFlagSellCircuit):
    """Exact byte-packed rank metadata; fixed and four-delay only."""
    def __init__(self,config):
        if config.max_delay!=4:
            raise ValueError("packed group end table requires exactly four delay steps")
        super().__init__(config)

    @staticmethod
    def _shader_source():
        return packed_group_end_flag_shader_source()

    @staticmethod
    def _make_incoming_layout(graph,delays,max_delay):
        return packed_group_end_sell_layout(graph,delays,max_delay)
