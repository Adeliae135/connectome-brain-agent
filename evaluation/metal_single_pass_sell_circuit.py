"""Single-pass group accumulation in native Metal byte SELL.

Each packed key is read once. Keep the original group-sum order, seed
addition, active multiplication, trace writes and all state checks.
"""
from __future__ import annotations

from evaluation.metal_sell_circuit import SELL_ARRIVAL
from evaluation.metal_skip_inactive_sell_circuit import (
    MetalSkipInactiveSellCircuit, skip_inactive_shader_source, OLD, NEW,
)

ORIGINAL = SELL_ARRIVAL.replace(OLD, NEW)
SINGLE_PASS = r"""
    int base=ptr[i/32], lane=i%32;
    int end=pre[i], previous=-1, emitted_base=0;
    bool available=false;
    float sum=0.0f;
    for (int rank=0;rank<end;++rank) {
        int address=base+rank*32+lane;
        int packed=key[address], k=packed>>20;
        if (k!=previous) {
            if (previous>=0) {
                if (previous%2==0) e=e+sum; else h=h+sum;
            }
            previous=k;
            int emitted=t-(rings-k/2);
            available=emitted>=0 && emitted<steps;
            emitted_base=available?emitted*n:0;
            sum=0.0f;
        }
        if (available) {
            int source=packed&1048575;
            uchar event=spikes[emitted_base+source];
            if (event!=0) sum=sum+float(event)*weights[address];
        }
    }
    if (previous>=0) {
        if (previous%2==0) e=e+sum; else h=h+sum;
    }
"""


def single_pass_shader_source():
    source=skip_inactive_shader_source()
    if source.count(ORIGINAL)!=1:
        raise RuntimeError("verified skip-inactive SELL traversal anchor changed")
    return source.replace(ORIGINAL,SINGLE_PASS)


class MetalSinglePassSellCircuit(MetalSkipInactiveSellCircuit):
    @staticmethod
    def _shader_source():
        return single_pass_shader_source()
