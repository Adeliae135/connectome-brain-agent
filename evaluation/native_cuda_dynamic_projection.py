"""Native CUDA emission-time dynamic weight projection into delayed rings.

The target-owned SELL traversal preserves original edge order within each
delay/polarity group, fresh group sum, then exactly one ring addition for
every globally present group, including absent local targets. It never
reconstructs in-flight events from later learned weights.
"""
from functools import lru_cache
import os
import torch
from core.prepared_heterogeneous_circuit import PreparedLearningCircuit

BLOCK=32
SOURCE_BITS=20
SOURCE_MASK=(1<<SOURCE_BITS)-1
GROUP_LIMIT=1<<(31-SOURCE_BITS)


def projection_layout(graph,delays,max_delay):
    n,e=graph.n_post,graph.edge_count
    if graph.n_pre!=n or n>1<<SOURCE_BITS or 2*max_delay>GROUP_LIMIT or e>=2**31:
        raise ValueError("native dynamic projection index domain exceeds int32")
    if len(delays)!=e or any(type(d) is not int or not 1<=d<=max_delay for d in delays):
        raise ValueError("invalid dynamic projection delays")
    src=graph.pre_indices.cpu().long()
    target=graph.post_indices.cpu().long()
    group=(torch.tensor(delays,dtype=torch.long)-1)*2+graph.is_inhibitory.cpu().long()
    order=torch.argsort(target*(2*max_delay)+group,stable=True)
    lengths=torch.bincount(target,minlength=n)
    blocks=(n+BLOCK-1)//BLOCK
    padded=torch.zeros(blocks*BLOCK,dtype=torch.long);padded[:n]=lengths
    ptr=torch.cat((torch.zeros(1,dtype=torch.long),padded.reshape(-1,BLOCK).amax(1).cumsum(0)*BLOCK))
    slots=int(ptr[-1])
    if slots>=2**31:
        raise ValueError("native dynamic SELL slot domain exceeds int32")
    keys=torch.zeros(max(1,slots),dtype=torch.int32)
    rows=torch.full((max(1,slots),),-1,dtype=torch.int32)
    present=torch.bincount(group,minlength=2*max_delay)>0
    if e:
        post=target[order]
        csr=torch.cat((torch.zeros(1,dtype=torch.long),lengths.cumsum(0)))
        rank=torch.arange(e,dtype=torch.long)-csr[post]
        addr=ptr[post//BLOCK]+rank*BLOCK+post%BLOCK
        packed=(group[order]<<SOURCE_BITS)|src[order]
        if not bool(((packed>=0)&(packed<2**31)).all()):
            raise ValueError("native dynamic packed index overflow")
        keys.index_copy_(0,addr,packed.to(torch.int32))
        rows.index_copy_(0,addr,order.to(torch.int32))
    return tuple(t.to(graph.device).contiguous() for t in (ptr.to(torch.int32),lengths.to(torch.int32),keys,rows,present))


SIGNATURE="""torch::Tensor native_emit_project(torch::Tensor emitted,torch::Tensor weights,
    torch::Tensor ptr,torch::Tensor degree,torch::Tensor key,torch::Tensor rows,torch::Tensor present,
    torch::Tensor pending_exc,torch::Tensor pending_inh,int64_t logical_slot)"""

CUDA_SOURCE=r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <climits>
#include <cmath>
struct EmitShape {int64_t b,n,e,d,slots,step;};
void check_projection_tensor(torch::Tensor t,at::IntArrayRef shape,at::ScalarType dtype,c10::Device device){
    TORCH_CHECK(t.device()==device&&t.scalar_type()==dtype&&t.sizes()==shape&&t.is_contiguous(),
        "native projection tensor metadata mismatch");
}
__global__ void emit_project(const bool* sp,const float* weights,const int* ptr,
    const int* degree,const int* key,const int* rows,const bool* present,
    float* pe,float* pi,bool* ok,EmitShape s){
    int64_t id=int64_t(blockIdx.x)*blockDim.x+threadIdx.x;
    if(id>=s.b*s.n)return;
    int64_t b=id/s.n,i=id%s.n,block=i/32,lane=i%32;
    int64_t base=ptr[block],bound=ptr[block+1],end=degree[i],rank=0;
    if(base<0||bound<base||bound>s.slots||end<0||
        (end>0&&base+(end-1)*32+lane>=bound)){ok[id]=false;return;}
    bool valid=true;
    // Apply +0 to every present group even when this target has no local edge.
    // Distinct delay/polarity groups write distinct ring targets.
    for(int g=0;g<2*s.d;++g){
        float sum=0.0f;
        while(rank<end){
            int64_t address=base+rank*32+lane;
            int packed=key[address],group=packed>>20;
            if(packed<0||group<g||group>=2*s.d){ok[id]=false;return;}
            if(group>g)break;
            if(!present[g]){ok[id]=false;return;}
            int source=packed&1048575,row=rows[address];
            if(source<0||source>=s.n||row<0||row>=s.e){ok[id]=false;return;}
            float w=weights[b*s.e+row];
            sum=sum+float(sp[b*s.n+source])*w;
            ++rank;
        }
        if(present[g]){
            int64_t delay=1+g/2,slot=(s.step+delay)%s.d;
            float* ring=g%2?pi:pe;
            int64_t pos=(slot*s.b+b)*s.n+i;
            float next=ring[pos]+sum;
            valid=valid&&isfinite(sum)&&sum>=0&&isfinite(next)&&next>=0;
            ring[pos]=next;
        }
    }
    ok[id]=valid&&rank==end;
}
"""+SIGNATURE+r"""{
    TORCH_CHECK(emitted.is_cuda()&&emitted.dim()==2&&weights.dim()==2&&
        pending_exc.dim()==3&&key.dim()==1,"native projection requires ordered CUDA tensors");
    auto device=emitted.device();
    int64_t b=emitted.size(0),n=emitted.size(1),e=weights.size(1),d=pending_exc.size(0),slots=key.numel();
    TORCH_CHECK(b>0&&n>0&&n<=1048576&&e>=0&&e<INT_MAX&&d>0&&d<=1024&&
        slots>0&&slots<INT_MAX&&logical_slot>=0&&logical_slot<d&&b<=INT_MAX/n&&
        d<=INT_MAX/(b*n)&&e<=INT_MAX/b,"native projection launch exceeds checked domain");
    check_projection_tensor(emitted,{b,n},at::kBool,device);
    check_projection_tensor(weights,{b,e},at::kFloat,device);
    check_projection_tensor(ptr,{(n+31)/32+1},at::kInt,device);
    check_projection_tensor(degree,{n},at::kInt,device);
    check_projection_tensor(key,{slots},at::kInt,device);
    check_projection_tensor(rows,{slots},at::kInt,device);
    check_projection_tensor(present,{2*d},at::kBool,device);
    check_projection_tensor(pending_exc,{d,b,n},at::kFloat,device);
    check_projection_tensor(pending_inh,{d,b,n},at::kFloat,device);
    TORCH_CHECK(pending_exc.data_ptr()!=pending_inh.data_ptr(),"projection rings must be independent");
    c10::cuda::CUDAGuard guard(device);
    auto stream=at::cuda::getCurrentCUDAStream();
    auto valid=torch::empty({b,n},emitted.options());
    EmitShape s={b,n,e,d,slots,logical_slot};
    int threads=128;
    emit_project<<<(b*n+threads-1)/threads,threads,0,stream>>>(
        emitted.data_ptr<bool>(),weights.data_ptr<float>(),ptr.data_ptr<int>(),degree.data_ptr<int>(),
        key.data_ptr<int>(),rows.data_ptr<int>(),present.data_ptr<bool>(),
        pending_exc.data_ptr<float>(),pending_inh.data_ptr<float>(),valid.data_ptr<bool>(),s);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return valid;
}
"""


@lru_cache(maxsize=1)
def build_projection():
    from torch.utils.cpp_extension import load_inline
    os.environ.setdefault("MAX_JOBS","1")
    return load_inline(name="connectome_native_cuda_emit_projection_v1",cpp_sources=SIGNATURE+";",
        cuda_sources=CUDA_SOURCE,functions=["native_emit_project"],with_cuda=True,
        extra_cflags=["-O3","-ffp-contract=off","-fno-fast-math"],
        extra_cuda_cflags=["-O3","--fmad=false","--prec-div=true","--ftz=false"],verbose=False)


class NativeCudaProjectionLearningCircuit(PreparedLearningCircuit):
    """Opt-in target-owned emission-time projection, existing learning rule."""
    def __init__(self,config,*,dynamics_mode="compiled_precise",learning_mode="compiled_validated"):
        if config.connectivity.device.type!="cuda" or config.connectivity.dtype!=torch.float32:
            raise ValueError("native projection learning requires actual FP32 CUDA")
        if dynamics_mode=="compiled":
            raise ValueError("native projection requires precise dynamics")
        # Prepare owned graph and ordinary learning without constructing a
        # redundant compiler projection. Only this subclass overrides the hook.
        super().__init__(config,projection_mode="dense",dynamics_mode=dynamics_mode,learning_mode=learning_mode)
        self._projection_mode="compiled_group"
        self._native_layout=projection_layout(self._config.connectivity,self._config.delay_steps,self._config.max_delay)
        self._layout_guard=tuple(t.clone() for t in self._native_layout)
        self._native_projection=build_projection()
        self.native_projection_calls=0
        self._projection_valid=None

    def _project_compiled_group(self,emitted,plasticity,step,pending_exc,pending_inh):
        if self._projection_valid is None:
            raise RuntimeError("native projection must run inside checked chunk")
        # Snapshot the current learned weights at emission; ring additions
        # remain independent of all later mutations to the plasticity state.
        weights=plasticity.weights_nS.contiguous()
        pe=pending_exc.contiguous();pi=pending_inh.contiguous()
        valid=self._native_projection.native_emit_project(
            emitted.contiguous(),weights,*self._native_layout,pe,pi,step%pending_exc.shape[0])
        if pe is not pending_exc:pending_exc.copy_(pe)
        if pi is not pending_inh:pending_inh.copy_(pi)
        self.native_projection_calls+=1
        self._projection_valid=self._projection_valid & valid.all()

    def _run_tensor_chunk(self,*args,**kwargs):
        if self._projection_valid is not None:
            raise RuntimeError("concurrent native projection chunk")
        # Exact private derived-layout integrity, no per-step host decision.
        self._projection_valid=torch.stack(tuple((t==g).all() for t,g in zip(self._native_layout,self._layout_guard,strict=True))).all()
        try:
            out=super()._run_tensor_chunk(*args,**kwargs)
            return (*out[:-1],out[-1] & self._projection_valid)
        finally:
            self._projection_valid=None
