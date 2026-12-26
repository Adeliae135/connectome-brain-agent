"""Opt-in exact aligned vector loads from a compact fixed Metal dictionary."""
from __future__ import annotations

import torch
from evaluation.metal_intrinsic_dictionary_sell_circuit import (
    MetalIntrinsicDictionarySellCircuit, intrinsic_dictionary_sell_shader_source,
)

OLD=r"""    int p=1+n+id;
    float capacitance=params[p], leak=params[p+count], rest=params[p+2*count];
    float slope=params[p+3*count], threshold=params[p+4*count], cutoff=params[p+5*count];
    float reset=params[p+6*count], coupling=params[p+7*count], tau=params[p+8*count], adapt=params[p+9*count];"""
NEW=r"""    int header=(1+n+3)&~3;
    const device float4* rows=reinterpret_cast<const device float4*>(params+header);
    int p=3*id;
    float4 a=rows[p], b=rows[p+1], c=rows[p+2];
    float capacitance=a.x, leak=a.y, rest=a.z;
    float slope=a.w, threshold=b.x, cutoff=b.y;
    float reset=b.z, coupling=b.w, tau=c.x, adapt=c.y;"""


def vector_intrinsic_dictionary_shader_source():
    source=intrinsic_dictionary_sell_shader_source()
    if source.count(OLD)!=1:
        raise RuntimeError("verified compact intrinsic lookup anchor changed")
    return source.replace(OLD,NEW)


def vector_header(n):
    if type(n) is not int or not 1<=n<=2**20:
        raise ValueError("invalid intrinsic neuron count")
    return ((1+n+3)//4)*4


def vectorize_intrinsic_table(table,n,count):
    header=vector_header(n)
    if (type(count) is not int or not 1<=count<=4096 or table.dtype!=torch.float32
        or table.ndim!=1 or table.numel()!=1+n+10*count or not table.is_contiguous()):
        raise ValueError("invalid field-major intrinsic dictionary")
    cpu=table.cpu().contiguous()
    ids=cpu[1:1+n]
    if (float(cpu[0])!=count or not bool(torch.isfinite(cpu).all())
        or not bool(((ids>=0)&(ids<count)&(ids==ids.long())).all())):
        raise ValueError("invalid exact intrinsic dictionary count or row IDs")
    rows=cpu[1+n:].reshape(10,count).t().contiguous()
    p=table.new_zeros((header+12*count,))
    p[:1+n]=table[:1+n]
    # Keep all original field bits in the first ten float32 values.
    p[header:].reshape(count,12)[:,:10]=rows.to(table.device)
    if p.storage_offset()!=0 or p.numel()>=10*n or not p.is_contiguous():
        raise ValueError("vector intrinsic storage does not reduce full table")
    got=p.cpu()
    if not torch.equal(got[:1+n].view(torch.int32),cpu[:1+n].view(torch.int32)):
        raise RuntimeError("vector intrinsic header differs")
    decoded=got[header:].reshape(count,12)[:,:10].contiguous()
    if not torch.equal(decoded.view(torch.int32),rows.view(torch.int32)):
        raise RuntimeError("vector intrinsic field bits differ")
    return p


class MetalVectorIntrinsicDictionarySellCircuit(MetalIntrinsicDictionarySellCircuit):
    """Exact row-major 12-float vector dictionary; same validated ID guard."""
    @staticmethod
    def _shader_source():
        return vector_intrinsic_dictionary_shader_source()

    def __init__(self,config):
        super().__init__(config)
        n=self.original_intrinsic_bytes//40
        self._param_table=vectorize_intrinsic_table(self._param_table,n,self.intrinsic_dictionary_count)
        self.intrinsic_dictionary_bytes=self._param_table.numel()*self._param_table.element_size()
