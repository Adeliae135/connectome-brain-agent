"""Opt-in exact uniform fixed-synapse value for compact Metal inference."""
from __future__ import annotations

import torch
from evaluation.metal_packed_group_end_flag_sell_circuit import packed_group_end_sell_layout
from evaluation.metal_intrinsic_dictionary_sell_circuit import (
    MetalIntrinsicDictionarySellCircuit, intrinsic_dictionary_sell_shader_source,
)

REPLACEMENTS=(
    ("    uint word0=as_type<uint>(pre[2*i]), word1=as_type<uint>(pre[2*i+1]);",
     "    uint word0=as_type<uint>(pre[2*i]), word1=as_type<uint>(pre[2*i+1]);\n    float uniform_weight=weights[0];"),
    ("if (event!=0) sum=sum+float(event)*weights[address];",
     "if (event!=0) sum=sum+float(event)*uniform_weight;"),
)


def uniform_weight_dictionary_shader_source():
    source=intrinsic_dictionary_sell_shader_source()
    for old,new in REPLACEMENTS:
        if source.count(old)!=1:
            raise RuntimeError("verified uniform-weight source anchor changed")
        source=source.replace(old,new)
    return source


def exact_uniform_weight(weights):
    if weights.dtype!=torch.float32 or weights.ndim!=1 or weights.numel()<1:
        raise ValueError("uniform fixed weight requires a nonempty FP32 vector")
    cpu=weights.detach().cpu().contiguous()
    if not bool((torch.isfinite(cpu)&(cpu>=0)).all()):
        raise ValueError("uniform fixed weight must be finite and nonnegative")
    bits=cpu.view(torch.int32)
    if not bool((bits==bits[0]).all()):
        raise ValueError("nonuniform fixed synapse bit patterns")
    # Preserve exact bit representation, including signed zero.
    return weights[:1].clone().contiguous()


def uniform_weight_sell_layout(graph,delays,max_delay):
    scalar=exact_uniform_weight(graph.weights_nS)
    ptr,ranks,keys,original_weights=packed_group_end_sell_layout(graph,delays,max_delay)
    # A real rank always refers to an original edge; padded SELL slots
    # are never read. Check the full layout before replacing its values.
    if original_weights.numel()!=keys.numel() or scalar.numel()!=1:
        raise RuntimeError("invalid uniform-weight incoming layout")
    return ptr,ranks,keys,scalar


class MetalUniformWeightDictionarySellCircuit(MetalIntrinsicDictionarySellCircuit):
    """Only for graphs with identical original FP32 synapse weight bits."""
    @staticmethod
    def _shader_source():
        return uniform_weight_dictionary_shader_source()

    @staticmethod
    def _make_incoming_layout(graph,delays,max_delay):
        return uniform_weight_sell_layout(graph,delays,max_delay)
