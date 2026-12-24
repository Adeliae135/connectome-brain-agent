"""SELL-C32 incoming layout with packed source/group for native Metal.

Identical neuron and group-sum arithmetic to the original CSR shader.
The layout is rank-major within consecutive target blocks, improving
coalescence at the cost of padding. No default change.
"""
from __future__ import annotations

import torch
from evaluation.metal_incoming_circuit import METAL_SOURCE, MetalIncomingFixedCircuit

BLOCK=32
SOURCE_BITS=20
SOURCE_MASK=(1<<SOURCE_BITS)-1
GROUP_LIMIT=1<<(31-SOURCE_BITS)

# Only replace the incoming memory traversal, retaining the exact arithmetic
# and full-step/serialization kernels from the already verified candidate.
BEGIN="    int j=ptr[i], end=ptr[i+1];"
END="    return float2(e,h);"
SELL_ARRIVAL=r"""
    int base=ptr[i/32], lane=i%32;
    int rank=0, end=pre[i];
    while (rank<end) {
        int packed=key[base+rank*32+lane];
        int k=packed>>20;
        int delay=rings-k/2;
        int emitted=t-delay;
        float sum=0.0f;
        do {
            int address=base+rank*32+lane;
            int source=key[address]&1048575;
            if (emitted>=0 && emitted<steps) {
                sum=sum+float(spikes[emitted*n+source])*weights[address];
            }
            ++rank;
        } while (rank<end && (key[base+rank*32+lane]>>20)==k);
        if (k%2==0) e=e+sum; else h=h+sum;
    }
"""


def sell_shader_source():
    if METAL_SOURCE.count(BEGIN)!=1 or METAL_SOURCE.count(END)!=1:
        raise RuntimeError("verified base shader anchors changed")
    a=METAL_SOURCE.index(BEGIN)
    b=METAL_SOURCE.index(END,a)
    return METAL_SOURCE[:a]+SELL_ARRIVAL+METAL_SOURCE[b:]


def sell_layout(graph,delays,max_delay):
    n=graph.n_post
    e=graph.edge_count
    if graph.n_pre>1<<SOURCE_BITS or 2*max_delay>GROUP_LIMIT or e>=2**31:
        raise ValueError("SELL packed index domain exceeds checked int32")
    pre=graph.pre_indices.cpu().long()
    post=graph.post_indices.cpu().long()
    group=(max_delay-torch.tensor(delays,dtype=torch.long))*2+graph.is_inhibitory.cpu().long()
    order=torch.argsort(post*(2*max_delay)+group,stable=True)
    lengths=torch.bincount(post,minlength=n)
    blocks=(n+BLOCK-1)//BLOCK
    padded=torch.zeros(blocks*BLOCK,dtype=torch.long)
    padded[:n]=lengths
    max_degree=padded.reshape(-1,BLOCK).amax(1)
    block_ptr=torch.cat((torch.zeros(1,dtype=torch.long),max_degree.cumsum(0)*BLOCK))
    slots=int(block_ptr[-1])
    if slots>=2**31:
        raise ValueError("SELL padded slot domain exceeds checked int32")
    keys=torch.zeros(max(1,slots),dtype=torch.int32)
    weights=torch.zeros(max(1,slots),dtype=graph.dtype)
    if e:
        sorted_post=post[order]
        ptr=torch.cat((torch.zeros(1,dtype=torch.long),lengths.cumsum(0)))
        rank=torch.arange(e,dtype=torch.long)-ptr[sorted_post]
        index=block_ptr[sorted_post//BLOCK]+rank*BLOCK+sorted_post%BLOCK
        packed=(group[order]<<SOURCE_BITS)|pre[order]
        if not bool(((packed>=0)&(packed<2**31)).all()):
            raise ValueError("SELL packed index overflow")
        keys.index_copy_(0,index,packed.to(torch.int32))
        weights.index_copy_(0,index,graph.weights_nS.cpu()[order])
    return tuple(t.to(graph.device).contiguous() for t in
                 (block_ptr.to(torch.int32),lengths.to(torch.int32),keys,weights))


class MetalSellFixedCircuit(MetalIncomingFixedCircuit):
    @staticmethod
    def _make_incoming_layout(graph,delays,max_delay):
        return sell_layout(graph,delays,max_delay)

    @staticmethod
    def _shader_source():
        return sell_shader_source()
