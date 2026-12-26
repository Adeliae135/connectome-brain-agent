"""Opt-in exact intrinsic parameter dictionary for packed fixed Metal SELL."""
from __future__ import annotations

import torch
from evaluation.native_metal_learning_chunk import compress_neuron_parameter_table
from evaluation.metal_packed_group_end_flag_sell_circuit import (
    MetalPackedGroupEndFlagSellCircuit, packed_group_end_flag_shader_source,
)

OLD=r"""    float capacitance=params[i], leak=params[n+i], rest=params[2*n+i];
    float slope=params[3*n+i], threshold=params[4*n+i], cutoff=params[5*n+i];
    float reset=params[6*n+i], coupling=params[7*n+i], tau=params[8*n+i], adapt=params[9*n+i];"""
NEW=r"""    float count_f=params[0], id_f=params[1+i];
    if (!isfinite(count_f) || count_f<1.0f || count_f>4096.0f ||
        !isfinite(id_f) || id_f<0.0f || id_f>=count_f) {valid[i]=0;return;}
    int count=int(count_f), id=int(id_f);
    if (float(count)!=count_f || float(id)!=id_f) {valid[i]=0;return;}
    int p=1+n+id;
    float capacitance=params[p], leak=params[p+count], rest=params[p+2*count];
    float slope=params[p+3*count], threshold=params[p+4*count], cutoff=params[p+5*count];
    float reset=params[p+6*count], coupling=params[p+7*count], tau=params[p+8*count], adapt=params[p+9*count];"""


def intrinsic_dictionary_sell_shader_source():
    source=packed_group_end_flag_shader_source()
    if source.count(OLD)!=1:
        raise RuntimeError("verified intrinsic parameter load anchor changed")
    return source.replace(OLD,NEW)


def pack_intrinsic_table(table):
    if (table.dtype!=torch.float32 or table.ndim not in (2,3) or table.shape[0]!=10
            or (table.ndim==3 and table.shape[1]!=1) or not table.is_contiguous()):
        raise ValueError("expected contiguous ten-field FP32 intrinsic table")
    original=table.reshape(10,-1).contiguous()
    dictionary,ids=compress_neuron_parameter_table(original)
    count=dictionary.shape[1]; n=original.shape[1]
    # Exact numeric IDs avoid subnormal bitcasting on the GPU.
    packed=torch.cat((original.new_tensor([count]),ids.to(torch.float32),
                      dictionary.reshape(-1))).contiguous()
    if packed.numel()>=original.numel() or packed.numel()!=1+n+10*count:
        raise ValueError("intrinsic dictionary buffer does not reduce storage")
    cpu=packed.cpu()
    restored=cpu[1+n:].reshape(10,count).index_select(1,cpu[1:1+n].long()).contiguous()
    if not torch.equal(restored.view(torch.int32),original.cpu().contiguous().view(torch.int32)):
        raise RuntimeError("intrinsic dictionary buffer bit reconstruction mismatch")
    return packed,count


class MetalIntrinsicDictionarySellCircuit(MetalPackedGroupEndFlagSellCircuit):
    """Reuse learning dictionary proof, with no new native buffer ABI."""
    @staticmethod
    def _shader_source():
        return intrinsic_dictionary_sell_shader_source()

    def __init__(self,config):
        super().__init__(config)
        self.original_intrinsic_bytes=self._param_table.numel()*self._param_table.element_size()
        self._param_table,self.intrinsic_dictionary_count=pack_intrinsic_table(self._param_table)
        self.intrinsic_dictionary_bytes=self._param_table.numel()*self._param_table.element_size()
