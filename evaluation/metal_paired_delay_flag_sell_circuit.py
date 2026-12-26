"""Opt-in shared delay activity read for exact packed fixed Metal SELL."""
from __future__ import annotations

from evaluation.metal_group_end_flag_sell_circuit import GROUP_END_BODY
from evaluation.metal_packed_group_end_flag_sell_circuit import (
    MetalPackedGroupEndFlagSellCircuit, packed_group_end_flag_shader_source,
    OLD as PACK_OLD, NEW as PACK_NEW,
)

OLD=GROUP_END_BODY.replace(PACK_OLD,PACK_NEW)
NEW=r"""
    int base=ptr[i/32], lane=i%32, rank=0;
    uint word0=as_type<uint>(pre[2*i]), word1=as_type<uint>(pre[2*i+1]);
    for (int d=0;d<rings;++d) {
        uint word=(d<2)?word0:word1;
        uint pair=(word>>uint((d&1)*16))&65535u;
        int end0=int(pair&255u), end1=int(pair>>8);
        if (rank==end1) continue;
        int emitted=t-(rings-d);
        bool available=emitted>=0 && emitted<steps &&
            atomic_load_explicit(active+emitted,memory_order_relaxed)!=0;
        for (int polarity=0;polarity<2;++polarity) {
            int end=(polarity==0)?end0:end1;
            if (rank==end) continue;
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
                rank=end;
            }
            // Both present groups retain separate, ordered +0 or active sums.
            if (polarity==0) e=e+sum; else h=h+sum;
        }
    }
"""


def paired_delay_flag_shader_source():
    source=packed_group_end_flag_shader_source()
    if GROUP_END_BODY.count(PACK_OLD)!=1 or source.count(OLD)!=1:
        raise RuntimeError("verified packed group-end lookup anchor changed")
    return source.replace(OLD,NEW)


class MetalPairedDelayFlagSellCircuit(MetalPackedGroupEndFlagSellCircuit):
    """Reuse one flag read for the two polarity groups of each delay."""
    @staticmethod
    def _shader_source():
        return paired_delay_flag_shader_source()
