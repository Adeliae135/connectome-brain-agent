"""Exact inactive-edge load elision for native byte SELL, full output retained."""
from __future__ import annotations
from evaluation.metal_byte_sell_circuit import MetalByteSellFixedCircuit,byte_shader_source

OLD="""            if (emitted>=0 && emitted<steps) {
                sum=sum+float(spikes[emitted*n+source])*weights[address];
            }"""
NEW="""            if (emitted>=0 && emitted<steps) {
                uchar event=spikes[emitted*n+source];
                if (event!=0) sum=sum+float(event)*weights[address];
            }"""


def skip_inactive_shader_source():
    source=byte_shader_source()
    if source.count(OLD)!=1:
        raise RuntimeError("verified SELL arrival anchor changed")
    # Graph weights are finite and nonnegative (signed zero permitted).
    # Each local group starts at +0 and accumulates only nonnegative values.
    # An absent binary event contributes +0 or -0; under round-to-nearest,
    # adding either cannot alter that nonnegative accumulator, including +0.
    # Active multiplication and relative edge order remain unchanged.
    # The group addition into the pending seed always executes, including zero.
    return source.replace(OLD,NEW)


class MetalSkipInactiveSellCircuit(MetalByteSellFixedCircuit):
    @staticmethod
    def _shader_source():
        return skip_inactive_shader_source()
