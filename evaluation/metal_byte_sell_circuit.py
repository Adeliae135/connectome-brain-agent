"""Exact byte-valued spike history for already validated Metal SELL."""
from __future__ import annotations
import torch
from evaluation.metal_sell_circuit import MetalSellFixedCircuit,sell_shader_source


def byte_shader_source():
    # Only binary spike storage type changes. Full trace and all state/
    # arrival arithmetic, delay ordering and validity predicates are intact.
    source=sell_shader_source()
    if source.count("const device int* spikes")!=2 or source.count("device int* spikes")!=3 or source.count("spikes[offset]=int(emitted);")!=1:
        raise RuntimeError("base shader spike-history anchors changed")
    source=source.replace("const device int* spikes","const device uchar* spikes")
    source=source.replace("device int* spikes","device uchar* spikes")
    return source.replace("spikes[offset]=int(emitted);","spikes[offset]=uchar(emitted);")


class MetalByteSellFixedCircuit(MetalSellFixedCircuit):
    """Same logical 0/1 spike trace, physical one byte per stored event."""
    @staticmethod
    def _shader_source():
        return byte_shader_source()

    @staticmethod
    def _spike_history_dtype():
        return torch.uint8
