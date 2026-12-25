"""Generate exact periodic synthetic drive directly on Metal, opt-in benchmark."""
import argparse
from functools import lru_cache
from pathlib import Path
import torch
from evaluation.native_metal_streamed_drive import run

SOURCE=r"""
#include <metal_stdlib>
using namespace metal;
kernel void generate_drive(
    const device float* base [[buffer(0)]],
    device float* drive [[buffer(1)]],
    device float* reward [[buffer(2)]],
    constant int* shape [[buffer(3)]],
    uint tid [[thread_position_in_grid]]) {
    int n=shape[0],steps=shape[1],start=shape[2];
    if(tid>=uint(n*steps))return;
    int local=int(tid)/n, i=int(tid)%n, t=start+local;
    drive[tid]=(t%3==0 && i%3==(t/3)%3)?100000.0f:base[i];
    if(i==0)reward[local]=(t%16==13)?-1.0f:((t%8==5)?1.0f:0.0f);
}
"""

@lru_cache(maxsize=1)
def build_drive():
    if not torch.backends.mps.is_available() or not hasattr(torch.mps,"compile_shader"):
        raise RuntimeError("actual Metal shader required")
    return torch.mps.compile_shader(SOURCE)

def prepare_gpu_base(base,device):
    if base.device.type!="cpu" or device.type!="mps" or base.dtype!=torch.float32 or base.ndim!=3 or base.shape[:2]!=(1,1):
        raise ValueError("CPU FP32 basis and actual MPS required")
    if base.shape[-1]<1 or not bool(torch.isfinite(base).all()):
        raise ValueError("finite nonempty base required")
    return base.to(device).contiguous()

def make_gpu_chunk(base,start,steps,device):
    if base.device.type!="mps" or device.type!="mps" or device.index not in (None,base.device.index) or not base.is_contiguous() or base.dtype!=torch.float32 or base.ndim!=3 or base.shape[:2]!=(1,1):
        raise ValueError("contiguous MPS FP32 [1,1,n] basis required")
    n=base.shape[-1]
    if type(start) is not int or type(steps) is not int or start<0 or steps<1 or n<1 or n*steps>=2**31 or start+steps>=2**31:
        raise ValueError("invalid checked Metal drive domain")
    drive=base.new_empty((steps,1,n));reward=base.new_empty((steps,1))
    shape=torch.tensor([n,steps,start],device=device,dtype=torch.int32)
    build_drive().generate_drive(base,drive,reward,shape,threads=[n*steps,1,1],group_size=[min(n*steps,256),1,1])
    return drive,reward

def gpu_chunks(base,steps,chunk,device):
    if type(steps) is not int or type(chunk) is not int or not 1<=chunk<=steps:
        raise ValueError("invalid generated horizon")
    for start in range(0,steps,chunk):
        end=min(start+chunk,steps)
        yield end,*make_gpu_chunk(base,start,end-start,device)

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--output",type=Path,required=True);a=p.parse_args()
    if a.output.exists():raise FileExistsError("refuse to overwrite evidence")
    a.output.parent.mkdir(parents=True,exist_ok=True);torch.set_num_threads(2)
    run(a.output,generation_backend="mps",prepare_base=prepare_gpu_base,source_fn=gpu_chunks)
if __name__=="__main__":main()
