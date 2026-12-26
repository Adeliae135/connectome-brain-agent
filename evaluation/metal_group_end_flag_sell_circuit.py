"""Exact fixed Metal SELL with per-target stable group end ranks."""
from __future__ import annotations

import torch
from evaluation.metal_sell_circuit import sell_layout
from evaluation.metal_single_pass_sell_circuit import SINGLE_PASS
from evaluation.metal_activity_flag_sell_circuit import (
    MetalActivityFlagSellCircuit, activity_flag_shader_source, REPLACEMENTS,
)

# The active group-flag source from PR #483 must be exactly recognizable.
FLAG_BODY=SINGLE_PASS
for old,new,count in REPLACEMENTS:
    if old in FLAG_BODY:
        if FLAG_BODY.count(old)!=1:
            raise RuntimeError("unexpected active group anchor")
        FLAG_BODY=FLAG_BODY.replace(old,new)

GROUP_END_BODY=r"""
    int base=ptr[i/32], lane=i%32, rank=0;
    for (int k=0;k<2*rings;++k) {
        int end=pre[i*(2*rings)+k];
        if (rank==end) continue;
        int emitted=t-(rings-k/2);
        bool available=emitted>=0 && emitted<steps &&
            atomic_load_explicit(active+emitted,memory_order_relaxed)!=0;
        float sum=0.0f;
        if (available) {
            int emitted_base=emitted*n;
            for (;rank<end;++rank) {
                int address=base+rank*32+lane;
                int source=key[address]&1048575;
                uchar event=spikes[emitted_base+source];
                if (event!=0) sum=sum+float(event)*weights[address];
            }
        } else {
            // Whole present group is inactive; avoid all packed key reads.
            rank=end;
        }
        // Present groups always add their +0 or active sum in original order.
        if (k%2==0) e=e+sum; else h=h+sum;
    }
"""


def group_end_flag_shader_source():
    source=activity_flag_shader_source()
    if source.count(FLAG_BODY)!=1:
        raise RuntimeError("verified active SELL group anchor changed")
    return source.replace(FLAG_BODY,GROUP_END_BODY)


def group_end_ranks(graph,delays,max_delay):
    if type(max_delay) is not int or not 1<=max_delay<=8:
        raise ValueError("group-end delay domain requires 1..8")
    n=graph.n_post
    groups=2*max_delay
    e=graph.edge_count
    if n*groups>=2**31 or e>=2**31:
        raise ValueError("group-end index domain exceeds int32")
    d=torch.tensor(delays,dtype=torch.long)
    if d.numel()!=e or not bool(((d>=1)&(d<=max_delay)).all()):
        raise ValueError("delay domain does not match graph")
    post=graph.post_indices.cpu().long()
    group=(max_delay-d)*2+graph.is_inhibitory.cpu().long()
    counts=torch.bincount(post*groups+group,minlength=n*groups).reshape(n,groups)
    ends=counts.cumsum(dim=1)
    assert bool((ends>=0).all()) and bool((ends<2**31).all())
    assert int(ends[:,-1].sum())==e
    return ends.to(torch.int32).contiguous()


def group_end_sell_layout(graph,delays,max_delay):
    ptr,degree,keys,weights=sell_layout(graph,delays,max_delay)
    ends=group_end_ranks(graph,delays,max_delay)
    if not torch.equal(ends[:,-1],degree.cpu()):
        raise AssertionError("group ranks must exactly cover every original SELL row")
    return ptr,ends.reshape(-1).to(graph.device).contiguous(),keys,weights


class MetalGroupEndFlagSellCircuit(MetalActivityFlagSellCircuit):
    """Opt-in checked group bounds, unchanged fixed source/key data."""
    @staticmethod
    def _shader_source():
        return group_end_flag_shader_source()

    @staticmethod
    def _make_incoming_layout(graph,delays,max_delay):
        return group_end_sell_layout(graph,delays,max_delay)
