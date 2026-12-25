"""Native CPU/CUDA incoming history kernels, no production default.

One native host call per chunk, per-step CPU parallel loop or CUDA launch.
The same fixed recurrent arithmetic and pending reconstruction as Metal.
"""
from __future__ import annotations

from dataclasses import fields
from functools import lru_cache
import os
import torch

from core.adaptive_dynamics import AdExParameters,AdExState,ConductanceState
from core.prepared_heterogeneous_circuit import PreparedFixedCircuit
from evaluation.metal_incoming_circuit import incoming_layout
from evaluation.metal_sell_circuit import sell_layout


COMMON=r"""
struct Shape {int n,d,start,t,sub,e,mode;};
struct Constants {float de,di,er,ir,dt;};
struct Arrival {float e,h; bool ok;};

#ifdef __CUDACC__
#define NATIVE_INLINE __device__ __forceinline__
#define RN_EXP(x) expf(x)
#define RN_FINITE(x) isfinite(x)
#else
#define NATIVE_INLINE inline
#define RN_EXP(x) std::exp(x)
#define RN_FINITE(x) std::isfinite(x)
#endif

NATIVE_INLINE Arrival arrivals(const int* ptr,const int* pre,const int* key,
    const float* weights,const int* spikes,const float* seed,Shape s,int t,int i) {
    int slot=(s.start+t)%s.d;
    float e=t<s.d?seed[slot*s.n+i]:0.0f;
    float h=t<s.d?seed[(s.d+slot)*s.n+i]:0.0f;
    if(s.mode==0){
        int j=ptr[i],end=ptr[i+1];
        if(j<0||end<j||end>s.e) return {0,0,false};
        while(j<end){
            int k=key[j];
            if(k<0||k>=2*s.d) return {0,0,false};
            int emitted=t-(s.d-k/2);
            float sum=0.0f;
            do{
                int source=pre[j];
                if(source<0||source>=s.n) return {0,0,false};
                if(emitted>=0&&emitted<s.t)
                    sum=sum+float(spikes[emitted*s.n+source])*weights[j];
                ++j;
            }while(j<end&&key[j]==k);
            if(k%2==0)e=e+sum;else h=h+sum;
        }
    }else{
        int block=i/32,lane=i%32,base=ptr[block],bound=ptr[block+1],end=pre[i],rank=0;
        if(base<0||bound<base||bound>s.e||(bound-base)%32!=0||end<0||end>(bound-base)/32)
            return {0,0,false};
        while(rank<end){
            int packed=key[base+rank*32+lane],k=packed>>20;
            if(packed<0||k<0||k>=2*s.d)return {0,0,false};
            int emitted=t-(s.d-k/2);
            float sum=0.0f;
            do{
                int address=base+rank*32+lane,source=key[address]&1048575;
                if(source<0||source>=s.n)return {0,0,false};
                if(emitted>=0&&emitted<s.t)
                    sum=sum+float(spikes[emitted*s.n+source])*weights[address];
                ++rank;
            }while(rank<end&&(key[base+rank*32+lane]>>20)==k);
            if(k%2==0)e=e+sum;else h=h+sum;
        }
    }
    return {e,h,RN_FINITE(e)&&RN_FINITE(h)&&e>=0.0f&&h>=0.0f};
}

NATIVE_INLINE void step_one(float* state,const float* drive,const float* params,
    const int* ptr,const int* pre,const int* key,const float* weights,const float* seed,
    int* spikes,float* trace,int* valid,Shape s,Constants c,int t,int i){
    Arrival a=arrivals(ptr,pre,key,weights,spikes,seed,s,t,i);
    float v=state[i],w=state[s.n+i];
    float ge=state[2*s.n+i]*c.de+a.e,gi=state[3*s.n+i]*c.di+a.h;
    float ec=ge*(c.er-v),ic=gi*(c.ir-v),total=ec+ic;
    float current=drive[t*s.n+i];
    float cap=params[i],leak=params[s.n+i],rest=params[2*s.n+i];
    float slope=params[3*s.n+i],threshold=params[4*s.n+i],cutoff=params[5*s.n+i];
    float reset=params[6*s.n+i],coupling=params[7*s.n+i],tau=params[8*s.n+i],adapt=params[9*s.n+i];
    bool emitted=false;
    for(int sub=0;sub<s.sub;++sub){
        float ex=(v-threshold)/slope;
        if(ex<-50.0f)ex=-50.0f;else if(ex>20.0f)ex=20.0f;
        float exponential=(leak*slope)*RN_EXP(ex);
        float dv=(((-leak*(v-rest)+exponential)-w)+current+total)/cap;
        float dw=(coupling*(v-rest)-w)/tau;
        float candidate=v+c.dt*dv;
        w=w+c.dt*dw;
        bool crossing=!emitted&&candidate>=cutoff;
        v=(emitted||crossing)?reset:candidate;
        if(crossing)w=w+adapt;
        emitted=emitted||crossing;
    }
    state[i]=v;state[s.n+i]=w;state[2*s.n+i]=ge;state[3*s.n+i]=gi;
    int out=t*s.n+i,stride=s.t*s.n;
    trace[out]=v;trace[stride+out]=w;trace[2*stride+out]=ec;trace[3*stride+out]=ic;
    spikes[out]=int(emitted);
    valid[i]=int(bool(valid[i])&&a.ok&&RN_FINITE(v)&&RN_FINITE(w)&&RN_FINITE(ge)&&RN_FINITE(gi)
        &&ge>=0.0f&&gi>=0.0f&&RN_FINITE(ec)&&RN_FINITE(ic)&&RN_FINITE(total));
}

NATIVE_INLINE void pending_one(const int* ptr,const int* pre,const int* key,const float* weights,
    const int* spikes,const float* seed,float* pending,Shape s,int flat){
    int i=flat%s.n,slot=flat/s.n,first=(s.start+s.t)%s.d;
    int t=s.t+(slot-first+s.d)%s.d;
    Arrival a=arrivals(ptr,pre,key,weights,spikes,seed,s,t,i);
    // Invalid bounds/numerics must fail the outer checkpoint validator.
    pending[flat]=a.ok?a.e:-1.0f;pending[s.n*s.d+flat]=a.ok?a.h:-1.0f;
}
"""

HOST_CHECK=r"""
static void check_tensor(const torch::Tensor& x,int64_t size,at::ScalarType dtype,
                        const c10::Device& device){
    TORCH_CHECK(x.numel()==size&&x.scalar_type()==dtype&&x.device()==device&&x.is_contiguous(),
                "native incoming tensor contract violated");
}
static Shape check_all(const torch::Tensor& state,const torch::Tensor& drive,const torch::Tensor& params,
    const torch::Tensor& ptr,const torch::Tensor& pre,const torch::Tensor& key,const torch::Tensor& weights,
    const torch::Tensor& seed,const torch::Tensor& spikes,const torch::Tensor& trace,
    const torch::Tensor& valid,const torch::Tensor& pending,int64_t n,int64_t d,
    int64_t start,int64_t t,int64_t sub,int64_t mode,bool cuda){
    TORCH_CHECK(n>0&&n<=1000000&&d>0&&d<=1000000&&start>=0&&start<d&&
        t>0&&t<=1000000&&sub>0&&sub<=1000000&&n*t*4<INT32_MAX&&n*d*2<INT32_MAX&&
        (mode==0||(mode==1&&n<=(1<<20)&&d<=1024)),
        "native incoming dimension bounds");
    auto device=state.device();TORCH_CHECK(device.is_cuda()==cuda&&(cuda||device.is_cpu()),"wrong device");
    int64_t e=weights.numel();TORCH_CHECK(e<INT32_MAX,"edge index overflow");
    check_tensor(state,4*n,at::kFloat,device);
    check_tensor(drive,t*n,at::kFloat,device);
    check_tensor(params,10*n,at::kFloat,device);
    check_tensor(ptr,mode==0?n+1:(n+31)/32+1,at::kInt,device);
    // Empty graph sentinel uses one storage location but zero traversed rows.
    check_tensor(pre,mode==0?e:n,at::kInt,device);check_tensor(key,e,at::kInt,device);
    check_tensor(weights,e,at::kFloat,device);
    check_tensor(seed,2*d*n,at::kFloat,device);
    check_tensor(spikes,t*n,at::kInt,device);
    check_tensor(trace,4*t*n,at::kFloat,device);
    check_tensor(valid,n,at::kInt,device);
    check_tensor(pending,2*d*n,at::kFloat,device);
    return {int(n),int(d),int(start),int(t),int(sub),int(e),int(mode)};
}
"""

ARGS=r"""torch::Tensor state,torch::Tensor drive,torch::Tensor params,torch::Tensor ptr,
    torch::Tensor pre,torch::Tensor key,torch::Tensor weights,torch::Tensor seed,
    torch::Tensor spikes,torch::Tensor trace,torch::Tensor valid,torch::Tensor pending,
    int64_t n,int64_t d,int64_t start,int64_t t,int64_t sub,int64_t mode,
    double de,double di,double er,double ir,double dt"""

CPP_SOURCE=r"""
#include <torch/extension.h>
#include <ATen/Parallel.h>
#include <cmath>
#include <climits>
"""+COMMON+HOST_CHECK+r"""
void native_cpu("""+ARGS+r"""){
    Shape s=check_all(state,drive,params,ptr,pre,key,weights,seed,spikes,trace,valid,pending,n,d,start,t,sub,mode,false);
    Constants c={float(de),float(di),float(er),float(ir),float(dt)};
    auto st=state.data_ptr<float>(),dr=drive.data_ptr<float>(),pa=params.data_ptr<float>();
    auto p=ptr.data_ptr<int>(),pr=pre.data_ptr<int>(),k=key.data_ptr<int>();
    auto we=weights.data_ptr<float>(),se=seed.data_ptr<float>(),tr=trace.data_ptr<float>(),pn=pending.data_ptr<float>();
    auto sp=spikes.data_ptr<int>(),va=valid.data_ptr<int>();
    for(int step=0;step<s.t;++step){
        at::parallel_for(0,s.n,512,[&](int64_t a,int64_t b){
            for(int64_t i=a;i<b;++i)step_one(st,dr,pa,p,pr,k,we,se,sp,tr,va,s,c,step,int(i));
        });
    }
    at::parallel_for(0,int64_t(s.n)*s.d,512,[&](int64_t a,int64_t b){
        for(int64_t i=a;i<b;++i)pending_one(p,pr,k,we,sp,se,pn,s,int(i));
    });
}
"""

CUDA_SOURCE=r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <climits>
"""+COMMON+HOST_CHECK+r"""
__global__ void step_gpu(float* st,const float* dr,const float* pa,const int* p,const int* pr,
    const int* k,const float* we,const float* se,int* sp,float* tr,int* va,Shape s,Constants c,int step){
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i<s.n)step_one(st,dr,pa,p,pr,k,we,se,sp,tr,va,s,c,step,i);
}
__global__ void pending_gpu(const int* p,const int* pr,const int* k,const float* we,const int* sp,
    const float* se,float* pn,Shape s){
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i<s.n*s.d)pending_one(p,pr,k,we,sp,se,pn,s,i);
}
void native_cuda("""+ARGS+r"""){
    Shape s=check_all(state,drive,params,ptr,pre,key,weights,seed,spikes,trace,valid,pending,n,d,start,t,sub,mode,true);
    c10::cuda::CUDAGuard guard(state.device());
    cudaStream_t stream=at::cuda::getCurrentCUDAStream();
    Constants c={float(de),float(di),float(er),float(ir),float(dt)};
    auto st=state.data_ptr<float>(),dr=drive.data_ptr<float>(),pa=params.data_ptr<float>();
    auto p=ptr.data_ptr<int>(),pr=pre.data_ptr<int>(),k=key.data_ptr<int>();
    auto we=weights.data_ptr<float>(),se=seed.data_ptr<float>(),tr=trace.data_ptr<float>(),pn=pending.data_ptr<float>();
    auto sp=spikes.data_ptr<int>(),va=valid.data_ptr<int>();
    int threads=128;
    for(int step=0;step<s.t;++step){
        step_gpu<<<(s.n+threads-1)/threads,threads,0,stream>>>(st,dr,pa,p,pr,k,we,se,sp,tr,va,s,c,step);
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    }
    pending_gpu<<<(s.n*s.d+threads-1)/threads,threads,0,stream>>>(p,pr,k,we,sp,se,pn,s);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}
"""


def byte_history_source(source):
    """Change only physical binary history storage; retain all arithmetic."""
    anchors={
        "const int* spikes":2,"int* spikes":3,"int* sp,":2 if "step_gpu(" in source else 0,
        "spikes[out]=int(emitted);":1,
        "check_tensor(spikes,t*n,at::kInt,device)":1,
        "auto sp=spikes.data_ptr<int>(),va=valid.data_ptr<int>();":1,
    }
    if any(source.count(old)!=count for old,count in anchors.items()):
        raise RuntimeError("native history source anchors changed")
    return ("#include <cstdint>\n"+source
        .replace("const int* spikes","const uint8_t* spikes")
        .replace("int* spikes","uint8_t* spikes")
        .replace("const int* sp,","const uint8_t* sp,")
        .replace("int* sp,","uint8_t* sp,")
        .replace("spikes[out]=int(emitted);","spikes[out]=uint8_t(emitted);")
        .replace("check_tensor(spikes,t*n,at::kInt,device)","check_tensor(spikes,t*n,at::kByte,device)")
        .replace("auto sp=spikes.data_ptr<int>(),va=valid.data_ptr<int>();",
                 "auto sp=spikes.data_ptr<uint8_t>();auto va=valid.data_ptr<int>();"))


def skip_inactive_source(source):
    """Only omit zero-event weight loads/products on byte-history variants."""
    replacements=(
        ("                if(emitted>=0&&emitted<s.t)\n"
         "                    sum=sum+float(spikes[emitted*s.n+source])*weights[j];",
         "                if(emitted>=0&&emitted<s.t){\n"
         "                    uint8_t event=spikes[emitted*s.n+source];\n"
         "                    if(event!=0)sum=sum+float(event)*weights[j];\n"
         "                }"),
        ("                if(emitted>=0&&emitted<s.t)\n"
         "                    sum=sum+float(spikes[emitted*s.n+source])*weights[address];",
         "                if(emitted>=0&&emitted<s.t){\n"
         "                    uint8_t event=spikes[emitted*s.n+source];\n"
         "                    if(event!=0)sum=sum+float(event)*weights[address];\n"
         "                }"),
    )
    if "const uint8_t* spikes" not in source:
        raise ValueError("inactive load elision requires byte history")
    for old,new in replacements:
        if source.count(old)!=1:
            raise RuntimeError("native inactive edge source anchor changed")
        source=source.replace(old,new)
    return source


SINGLE_PASS_OLD=r"""        while(rank<end){
            int packed=key[base+rank*32+lane],k=packed>>20;
            if(packed<0||k<0||k>=2*s.d)return {0,0,false};
            int emitted=t-(s.d-k/2);
            float sum=0.0f;
            do{
                int address=base+rank*32+lane,source=key[address]&1048575;
                if(source<0||source>=s.n)return {0,0,false};
                if(emitted>=0&&emitted<s.t){
                    uint8_t event=spikes[emitted*s.n+source];
                    if(event!=0)sum=sum+float(event)*weights[address];
                }
                ++rank;
            }while(rank<end&&(key[base+rank*32+lane]>>20)==k);
            if(k%2==0)e=e+sum;else h=h+sum;
        }"""
SINGLE_PASS_NEW=r"""        int previous=-1,emitted_base=0;
        bool available=false;
        float sum=0.0f;
        for(;rank<end;++rank){
            int address=base+rank*32+lane;
            int packed=key[address],k=packed>>20;
            if(packed<0||k<0||k>=2*s.d)return {0,0,false};
            int source=packed&1048575;
            if(source<0||source>=s.n)return {0,0,false};
            if(k!=previous){
                if(previous>=0){
                    if(previous%2==0)e=e+sum;else h=h+sum;
                }
                previous=k;
                int emitted=t-(s.d-k/2);
                available=emitted>=0&&emitted<s.t;
                emitted_base=available?emitted*s.n:0;
                sum=0.0f;
            }
            if(available){
                uint8_t event=spikes[emitted_base+source];
                if(event!=0)sum=sum+float(event)*weights[address];
            }
        }
        if(previous>=0){
            if(previous%2==0)e=e+sum;else h=h+sum;
        }"""


def single_pass_source(source):
    """Single packed-key load, unchanged source/group checks and group additions."""
    if source.count(SINGLE_PASS_OLD)!=1:
        raise RuntimeError("verified native skip-inactive SELL traversal anchor changed")
    return source.replace(SINGLE_PASS_OLD,SINGLE_PASS_NEW)


def cuda_block_source(source):
    """Add a validated host-only launch block size to the existing CUDA kernel."""
    old="void native_cuda("+ARGS+"){"
    new="void native_cuda("+ARGS+",int64_t block_size){"
    if source.count(old)!=1 or source.count("    int threads=128;")!=1:
        raise RuntimeError("verified native CUDA launch anchors changed")
    return source.replace(old,new).replace(
        "    int threads=128;",
        "    TORCH_CHECK(block_size==64||block_size==128||block_size==256,\"unsupported native CUDA block size\");\n    int threads=int(block_size);"
    )



def cuda_bitpacked_source(source):
    """Compress GPU-only recurrent history with an exact warp ballot.

    Preserve the public byte spike trace, all FP32 arithmetic, validation,
    grouping, and checkpoint format. Only the private lookup changes.
    """
    def swap(old,new,count=1):
        nonlocal source
        if source.count(old)!=count:
            raise RuntimeError("native bitpacked source anchor changed")
        source=source.replace(old,new)
    swap("const uint8_t* spikes","const uint32_t* history",2)
    swap("uint8_t* spikes,float* trace","const uint32_t* history,uint8_t* spikes,float* trace")
    swap("arrivals(ptr,pre,key,weights,spikes,seed,s,t,i)","arrivals(ptr,pre,key,weights,history,seed,s,t,i)",2)
    swap("uint8_t event=spikes[emitted*s.n+source];",
         "uint8_t event=uint8_t((history[emitted*((s.n+31)/32)+(source>>5)]>>(source&31))&1u);")
    swap("emitted_base=available?emitted*s.n:0;",
         "emitted_base=available?emitted*((s.n+31)/32):0;")
    swap("uint8_t event=spikes[emitted_base+source];",
         "uint8_t event=uint8_t((history[emitted_base+(source>>5)]>>(source&31))&1u);")
    swap("NATIVE_INLINE void step_one(","NATIVE_INLINE bool step_one(")
    swap("&&RN_FINITE(total));\n}","&&RN_FINITE(total));\n    return emitted;\n}")
    swap("uint8_t* sp,float* tr","uint32_t* history,uint8_t* sp,float* tr")
    swap("    if(i<s.n)step_one(st,dr,pa,p,pr,k,we,se,sp,tr,va,s,c,step,i);",
         """    // Every lane participates, including padded tail lanes.
    bool event=false;
    if(i<s.n)event=step_one(st,dr,pa,p,pr,k,we,se,history,sp,tr,va,s,c,step,i);
    uint32_t word=__ballot_sync(0xffffffffu,event);
    if((threadIdx.x&31)==0&&i<s.n)
        history[step*((s.n+31)/32)+(i>>5)]=word;""")
    swap("const uint8_t* sp,\n    const float* se","const uint32_t* history,\n    const float* se")
    swap("pending_one(p,pr,k,we,sp,se,pn,s,i)","pending_one(p,pr,k,we,history,se,pn,s,i)")
    swap("    int threads=128;",
         """    // Int32 shape is validated by check_all; history is a private same-stream tensor.
    auto packed_history=torch::empty({int64_t(s.t),int64_t((s.n+31)/32)},state.options().dtype(at::kInt));
    auto history=reinterpret_cast<uint32_t*>(packed_history.data_ptr<int>());
    int threads=128;""")
    swap("(st,dr,pa,p,pr,k,we,se,sp,tr,va,s,c,step);",
         "(st,dr,pa,p,pr,k,we,se,history,sp,tr,va,s,c,step);")
    swap("(p,pr,k,we,sp,se,pn,s);","(p,pr,k,we,history,se,pn,s);")
    return source



NATIVE_ANALOG_STORE="    trace[out]=v;trace[stride+out]=w;trace[2*stride+out]=ec;trace[3*stride+out]=ic;\n"
NATIVE_ANALOG_CONTRACT="    check_tensor(trace,4*t*n,at::kFloat,device);"
NATIVE_SPIKE_ONLY_CONTRACT="    check_tensor(trace,1,at::kFloat,device);"


def cuda_spike_only_source(source):
    """Only remove analog output writes, retaining the exact validity predicate."""
    if source.count(NATIVE_ANALOG_STORE)!=1 or source.count(NATIVE_ANALOG_CONTRACT)!=1:
        raise RuntimeError("verified native analog output anchors changed")
    return source.replace(NATIVE_ANALOG_STORE,"").replace(NATIVE_ANALOG_CONTRACT,NATIVE_SPIKE_ONLY_CONTRACT)



def cuda_degree_balanced_source(source):
    """Use a bijection from sorted SELL rows to canonical neuron IDs.

    The private pre tensor contains row lengths, forward permutation, inverse
    permutation. Every kernel checks both directions and retains canonical
    state, source IDs, spike traces and checkpoint indexing.
    """
    def swap(old,new,count=1):
        nonlocal source
        if source.count(old)!=count:
            raise RuntimeError("degree-balanced CUDA source anchor changed")
        source=source.replace(old,new)
    swap("Shape s,int t,int i) {","Shape s,int t,int i,int row) {")
    swap("int block=i/32,lane=i%32,base=ptr[block],bound=ptr[block+1],end=pre[i],rank=0;",
         "int block=row/32,lane=row%32,base=ptr[block],bound=ptr[block+1],end=pre[row],rank=0;")
    swap("Shape s,Constants c,int t,int i){","Shape s,Constants c,int t,int i,int row){")
    swap("arrivals(ptr,pre,key,weights,spikes,seed,s,t,i)","arrivals(ptr,pre,key,weights,spikes,seed,s,t,i,row)",2)
    swap("valid[i]=int(bool(valid[i])","valid[row]=int(bool(valid[row])")
    swap("    int i=flat%s.n,slot=flat/s.n,first=(s.start+s.t)%s.d;",
         """    int row=flat%s.n,slot=flat/s.n,first=(s.start+s.t)%s.d;
    int i=pre[s.n+row];
    if(i<0||i>=s.n||pre[2*s.n+i]!=row){
        return; // Invalid mapping leaves sentinel in initialized pending output.
    }
    int canonical=slot*s.n+i;""")
    swap("pending[flat]=a.ok?a.e:-1.0f;pending[s.n*s.d+flat]=a.ok?a.h:-1.0f;",
         "pending[canonical]=a.ok?a.e:-1.0f;pending[s.n*s.d+canonical]=a.ok?a.h:-1.0f;")
    swap("check_tensor(pre,mode==0?e:n,at::kInt,device);",
         "TORCH_CHECK(mode==1,\"degree-balanced layout requires SELL\");check_tensor(pre,3*n,at::kInt,device);")
    swap("""    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i<s.n)step_one(st,dr,pa,p,pr,k,we,se,sp,tr,va,s,c,step,i);""",
         """    int row=blockIdx.x*blockDim.x+threadIdx.x;
    if(row<s.n){
        int i=pr[s.n+row];
        if(i<0||i>=s.n||pr[2*s.n+i]!=row){va[row]=0;return;}
        step_one(st,dr,pa,p,pr,k,we,se,sp,tr,va,s,c,step,i,row);
    }""")
    return source


@lru_cache(maxsize=12)
def build_native(cuda=False,byte_history=False,skip_inactive=False,single_pass=False,tuned=False,bitpacked=False,spike_only=False,degree_balanced=False):
    from torch.utils.cpp_extension import load_inline
    # Explicit toolchain/compile error, never silent fallback. Build once.
    os.environ.setdefault("MAX_JOBS","1")
    if os.name=="nt":
        cflags=["/O2","/fp:strict"]
    else:
        cflags=["-O3","-ffp-contract=off","-fno-fast-math"]
    if degree_balanced and (not cuda or not single_pass or bitpacked or tuned or spike_only):
        raise ValueError("degree-balanced layout requires standalone CUDA single-pass byte history")
    if spike_only and not bitpacked:
        raise ValueError("spike-only requires bitpacked CUDA history")
    if bitpacked and (not cuda or not single_pass or tuned):
        raise ValueError("bitpacked history requires fixed-block CUDA single-pass SELL")
    if tuned and (not cuda or not single_pass):
        raise ValueError("block tuning requires CUDA single-pass SELL")
    if single_pass and not skip_inactive:
        raise ValueError("single pass requires skip-inactive byte history")
    if skip_inactive and not byte_history:
        raise ValueError("inactive load elision requires byte history")
    source=byte_history_source(CPP_SOURCE) if byte_history else CPP_SOURCE
    cuda_source=byte_history_source(CUDA_SOURCE) if cuda and byte_history else CUDA_SOURCE
    if skip_inactive:
        source=skip_inactive_source(source)
        if cuda:
            cuda_source=skip_inactive_source(cuda_source)
    if single_pass:
        source=single_pass_source(source)
        if cuda:
            cuda_source=single_pass_source(cuda_source)
    functions=["native_cpu"]
    if cuda:
        if tuned:
            cuda_source=cuda_block_source(cuda_source)
        if bitpacked:
            cuda_source=cuda_bitpacked_source(cuda_source)
        if spike_only:
            cuda_source=cuda_spike_only_source(cuda_source)
        if degree_balanced:
            cuda_source=cuda_degree_balanced_source(cuda_source)
        source+="\nvoid native_cuda("+ARGS+(",int64_t block_size" if tuned else "")+");\n"
        functions.append("native_cuda")
    name="connectome_native_incoming_cuda_v1" if cuda else "connectome_native_incoming_cpu_v1"
    return load_inline(name=name+("_byte" if byte_history else "")+("_skip" if skip_inactive else "")+("_single" if single_pass else "")+("_tuned" if tuned else "")+("_bits" if bitpacked else "")+("_spikes" if spike_only else "")+("_degree" if degree_balanced else ""),
        cpp_sources=source,cuda_sources=cuda_source if cuda else None,functions=functions,
        extra_cflags=cflags,extra_cuda_cflags=["-O3","--fmad=false","--prec-div=true","--ftz=false"] if cuda else None,
        with_cuda=cuda,verbose=False)


class NativeIncomingFixedCircuit(PreparedFixedCircuit):
    def __init__(self,config,*,layout='csr'):
        if layout not in ('csr','sell'):
            raise ValueError('native layout must be csr or sell')
        graph=config.connectivity
        if graph.device.type not in ("cpu","cuda") or (graph.device.type=="cuda" and not torch.cuda.is_available()):
            raise RuntimeError("actual CPU/CUDA required")
        if graph.dtype!=torch.float32:
            raise ValueError("native candidate FP32 only")
        super().__init__(config)
        self._mode=int(layout=='sell')
        self._incoming=self._make_incoming_layout(self._config.connectivity,self._config.delay_steps,self._config.max_delay)
        self._table=torch.stack([getattr(self._parameters,f.name) for f in fields(AdExParameters)]).contiguous()
        self._native=self._build_native(graph.device.type=="cuda")
        self._native_call=self._native.native_cuda if graph.device.type=="cuda" else self._native.native_cpu
        p=self._config.conductance
        self._constants=(float(self._decay_exc),float(self._decay_inh),p.excitatory_reversal_mV,
                         p.inhibitory_reversal_mV,self._config.dt_ms/self._config.substeps)
        self.last_native_dispatches=0
        self.last_native_host_calls=0
        self.last_spike_history_bytes=0
        self.last_analog_trace_bytes=0

    def _make_incoming_layout(self,graph,delays,max_delay):
        make_layout=sell_layout if self._mode else incoming_layout
        return make_layout(graph,delays,max_delay)

    @staticmethod
    def _build_native(cuda):
        return build_native(cuda)

    @staticmethod
    def _spike_history_dtype():
        return torch.int32

    @staticmethod
    def _retain_analog_trace():
        return True

    def _new_spike_history(self,steps,n,device):
        return torch.empty((steps,1,n),device=device,dtype=self._spike_history_dtype())

    @staticmethod
    def _new_pending_buffer(seed):
        return torch.empty_like(seed)

    def _run_tensor_chunk(self,current_pA,neural,syn,pending_exc,pending_inh,plasticity,
                          *,start,modulator,reward_active):
        steps,batch,n=current_pA.shape
        rings=pending_exc.shape[0]
        if batch!=1 or n*steps*4>=2**31:
            raise ValueError("native candidate batch one/int32 bounds")
        if plasticity is not None or modulator is not None or reward_active is not None:
            raise ValueError("native candidate fixed only")
        if bool(torch.stack([torch.signbit(t).any() for t in (pending_exc,pending_inh)]).any()):
            raise ValueError("negative-zero pending checkpoint not supported")
        state=torch.cat((neural.voltage_mV,neural.adaptation_pA,syn.excitatory_nS,syn.inhibitory_nS)).contiguous()
        seed=torch.stack((pending_exc,pending_inh)).contiguous()
        spikes=self._new_spike_history(steps,n,current_pA.device)
        self.last_spike_history_bytes=spikes.numel()*spikes.element_size()
        retain_analog=self._retain_analog_trace()
        trace=current_pA.new_empty((4,steps,1,n) if retain_analog else (1,))
        self.last_analog_trace_bytes=trace.numel()*trace.element_size()
        good=torch.ones(n,device=current_pA.device,dtype=torch.int32)
        pending=self._new_pending_buffer(seed)
        self._native_call(state,current_pA.contiguous(),self._table,*self._incoming,seed,spikes,trace,good,pending,
            n,rings,start%rings,steps,self._config.substeps,self._mode,*self._constants)
        self.last_native_dispatches=steps+1
        self.last_native_host_calls=1
        v,w,e,i=trace.unbind(0) if retain_analog else (None,None,None,None)
        neural=AdExState(state[0:1],state[1:2]);syn=ConductanceState(state[2:3],state[3:4])
        valid=(good==1).all()&torch.isfinite(pending).all()&(pending>=0).all()
        return v,w,spikes.bool(),e,i,neural,syn,pending[0],pending[1],None,valid


class NativeByteIncomingFixedCircuit(NativeIncomingFixedCircuit):
    """Exact 0/1 byte spike storage for CPU/CUDA, independent JIT build."""
    @staticmethod
    def _build_native(cuda):
        return build_native(cuda,byte_history=True)

    @staticmethod
    def _spike_history_dtype():
        return torch.uint8


class NativeSkipInactiveFixedCircuit(NativeByteIncomingFixedCircuit):
    """Exact zero-event weight load elision, full trace and checkpoint retained."""
    @staticmethod
    def _build_native(cuda):
        return build_native(cuda,byte_history=True,skip_inactive=True)


class NativeSinglePassSellCircuit(NativeSkipInactiveFixedCircuit):
    """Single-pass SELL only; the canonical checkpoint and trace are unchanged."""
    def __init__(self,config,*,layout="sell"):
        if layout!="sell":
            raise ValueError("single pass requires SELL layout")
        super().__init__(config,layout=layout)

    @staticmethod
    def _build_native(cuda):
        return build_native(cuda,byte_history=True,skip_inactive=True,single_pass=True)


class NativeCudaBlockTunedSellCircuit(NativeSinglePassSellCircuit):
    """Optional CUDA launch tuning, identical full-step arithmetic."""
    def __init__(self,config,*,block_size=128):
        self._validate_block_size(block_size)
        if config.connectivity.device.type!="cuda":
            raise ValueError("block tuning requires actual CUDA")
        super().__init__(config)
        self.set_block_size(block_size)

    @staticmethod
    def _validate_block_size(block_size):
        if type(block_size) is not int or block_size not in (64,128,256):
            raise ValueError("unsupported native CUDA block size")

    def set_block_size(self,block_size):
        self._validate_block_size(block_size)
        native_call=self._native.native_cuda
        self._native_call=lambda *args: native_call(*args,block_size)

    @staticmethod
    def _build_native(cuda):
        return build_native(cuda,byte_history=True,skip_inactive=True,single_pass=True,tuned=True)


class NativeCudaBitpackedSellCircuit(NativeSinglePassSellCircuit):
    """GPU-only packed recurrence with unchanged public byte spike history."""
    def __init__(self,config):
        if config.connectivity.device.type!="cuda":
            raise ValueError("bitpacked history requires actual CUDA")
        super().__init__(config)

    @staticmethod
    def _build_native(cuda):
        return build_native(cuda,byte_history=True,skip_inactive=True,single_pass=True,bitpacked=True)

    @staticmethod
    def private_history_bytes(neurons,steps):
        return ((neurons+31)//32)*steps*4


class NativeCudaSpikeOnlyCircuit(NativeCudaBitpackedSellCircuit):
    """Explicit fixed-circuit spikes and canonical checkpoint readout, no analog series."""

    @staticmethod
    def _build_native(cuda):
        return build_native(cuda,byte_history=True,skip_inactive=True,single_pass=True,
                            bitpacked=True,spike_only=True)

    @staticmethod
    def _retain_analog_trace():
        return False

    def simulate(self,current_pA,*,initial_state=None):
        raise ValueError("spike-only circuit requires explicit simulate_spikes()")

    @torch.no_grad()
    def simulate_spikes(self,current_pA,*,initial_state=None):
        return self._simulate_body(current_pA,initial_state=initial_state,spike_only=True)


class NativeCudaDegreeBalancedCircuit(NativeSinglePassSellCircuit):
    """Locally sorted SELL target rows; all externally visible IDs canonical."""
    def __init__(self,config,*,window=256):
        if config.connectivity.device.type!="cuda":
            raise ValueError("degree-balanced layout requires actual CUDA")
        if type(window) is not int or window not in (64,128,256,512):
            raise ValueError("unsupported degree window")
        self._window=window
        super().__init__(config)

    def _new_spike_history(self,steps,n,device):
        # If a corrupt mapping omits a target, later steps never read uninitialized history.
        return torch.zeros((steps,1,n),device=device,dtype=self._spike_history_dtype())

    @staticmethod
    def _new_pending_buffer(seed):
        return torch.full_like(seed,-1.)

    def _make_incoming_layout(self,graph,delays,max_delay):
        from evaluation.native_degree_balanced_layout import degree_balanced_layout
        return degree_balanced_layout(graph,delays,max_delay,window=self._window)

    @staticmethod
    def _build_native(cuda):
        return build_native(cuda,byte_history=True,skip_inactive=True,single_pass=True,degree_balanced=True)
