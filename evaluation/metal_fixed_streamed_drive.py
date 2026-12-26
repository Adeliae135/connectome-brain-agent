"""Exact globally indexed bounded fixed-inference synthetic inputs."""
from __future__ import annotations
import torch
from evaluation.native_metal_streamed_drive import make_chunk


def fixed_chunk(base,start,steps,regime,device):
    if (base.device.type!="cpu" or base.dtype!=torch.float32 or base.ndim!=3
            or base.shape[:2]!=(1,1) or base.shape[-1]<1):
        raise ValueError("base must be CPU FP32 [1,1,n]")
    if type(start) is not int or type(steps) is not int or start<0 or steps<1:
        raise ValueError("invalid global interval")
    if regime=="stress":
        current,reward=make_chunk(base,start,steps,device)
        del reward
        return current
    if regime!="sparse":
        raise ValueError("unknown fixed activity regime")
    current=torch.full((steps,1,base.shape[-1]),50.,dtype=torch.float32)
    for i in range((-start)%3,steps,3):
        phase=((start+i)//3)%101
        current[i,0,phase::101]=100000.
    return current.to(device)


def fixed_chunks(base,steps,chunk,regime,device):
    if type(steps) is not int or type(chunk) is not int or not 1<=chunk<=steps:
        raise ValueError("invalid fixed generated horizon")
    for start in range(0,steps,chunk):
        end=min(start+chunk,steps)
        yield start,fixed_chunk(base,start,end-start,regime,device)


def verify_fixed_drive(base,steps,chunk,regime,device=torch.device("cpu")):
    """Every input value checked independently against the original rule."""
    n=base.shape[-1]
    index=torch.arange(n)
    checked=0
    for start,current in fixed_chunks(base,steps,chunk,regime,device):
        current=current.cpu()
        for i in range(current.shape[0]):
            t=start+i
            if regime=="sparse":
                expected=torch.full_like(base[0,0],50.)
                if t%3==0:
                    expected=torch.where(index%101==t//3%101,100000.,expected)
            elif regime=="stress":
                expected=base[0,0]
                if t%3==0:
                    expected=torch.where(index%3==t//3%3,100000.,expected)
            else:
                raise ValueError("unknown fixed activity regime")
            if not torch.equal(current[i,0],expected):
                raise RuntimeError("generated drive differs from original global rule")
            checked+=n
        del current
    if checked!=n*steps:
        raise RuntimeError("fixed generated input coverage mismatch")
    return checked
