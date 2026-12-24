"""Explicit spike/checkpoint-only Metal SELL, no analog trace materialization."""
from __future__ import annotations
import torch
from evaluation.metal_byte_sell_circuit import MetalByteSellFixedCircuit,byte_shader_source

TRACE_WRITES="    trace[offset]=v; trace[stride+offset]=w; trace[2*stride+offset]=ec; trace[3*stride+offset]=ic;\n"


def spike_only_shader_source():
    source=byte_shader_source()
    if source.count(TRACE_WRITES)!=1:
        raise RuntimeError("verified analog trace store anchor changed")
    # All internal voltage, adaptation, conductance, currents, delays, and
    # per-step finite/nonnegative predicates remain identical. Only output
    # stores are omitted. The final canonical checkpoint is never omitted.
    return source.replace(TRACE_WRITES,"")


class MetalSpikeOnlyCircuit(MetalByteSellFixedCircuit):
    @staticmethod
    def _shader_source():
        return spike_only_shader_source()

    @staticmethod
    def _retain_analog_trace():
        return False

    def simulate(self,current_pA,*,initial_state=None):
        raise ValueError("spike-only circuit requires explicit simulate_spikes()")

    @torch.no_grad()
    def simulate_spikes(self,current_pA,*,initial_state=None):
        return self._simulate_body(current_pA,initial_state=initial_state,spike_only=True)
