"""One native CUDA host dispatch per complete checked learning chunk.

Reuses the validated native fixed AdEx arithmetic and target-owned
dynamic emission projection, then performs the local rule and optional
competition in ordered CUDA kernels. The native checkpoint and
PreparedLearningCircuit outer validation remain authoritative.
"""
from dataclasses import fields
from functools import lru_cache
import math
import os
import torch
from core.adaptive_dynamics import AdExParameters,AdExState,ConductanceState
from core.delayed_pair_stdp import DelayedPairSTDPState
from core.delayed_three_factor_stdp import DelayedThreeFactorSTDP,DelayedThreeFactorSTDPState
from core.prepared_heterogeneous_circuit import PreparedLearningCircuit
from evaluation.native_incoming_circuit import COMMON
from evaluation.native_cuda_dynamic_projection import CUDA_SOURCE as PROJECTION_SOURCE,projection_layout


def native_neural_math():
    begin="    float v=state[i],w=state[s.n+i];"
    end="    int out=t*s.n+i,stride=s.t*s.n;"
    if COMMON.count(begin)!=1 or COMMON.count(end)!=1:
        raise RuntimeError("native AdEx source anchors changed")
    return COMMON[COMMON.index(begin):COMMON.index(end)]


def projection_kernel():
    begin="struct EmitShape"
    end="torch::Tensor native_emit_project("
    anchor="ok[id]=valid&&rank==end;"
    if PROJECTION_SOURCE.count(begin)!=1 or PROJECTION_SOURCE.count(end)!=1 or PROJECTION_SOURCE.count(anchor)!=1:
        raise RuntimeError("dynamic projection source anchors changed")
    return PROJECTION_SOURCE[PROJECTION_SOURCE.index(begin):PROJECTION_SOURCE.index(end)].replace(anchor,"ok[id]=ok[id]&&valid&&rank==end;")


def budget_layout(graph):
    post=graph.post_indices.cpu().long()
    n=graph.n_post
    if graph.edge_count>=2**31:raise ValueError("budget edge domain exceeds int32")
    order=torch.argsort(post,stable=True)
    ptr=torch.cat((torch.zeros(1,dtype=torch.long),torch.bincount(post,minlength=n).cumsum(0)))
    return ptr.to(graph.device,dtype=torch.int32).contiguous(),order.to(graph.device,dtype=torch.int32).contiguous()


SIGNATURE="""void native_learning_chunk(
    torch::Tensor state,torch::Tensor drive,torch::Tensor params,
    torch::Tensor pe,torch::Tensor pi,torch::Tensor spikes,torch::Tensor trace,
    torch::Tensor arrival,torch::Tensor post,torch::Tensor weights,torch::Tensor history,
    torch::Tensor eligibility,torch::Tensor original,torch::Tensor source,
    torch::Tensor target,torch::Tensor delay,torch::Tensor inhibitory,
    torch::Tensor ptr,torch::Tensor degree,torch::Tensor key,torch::Tensor rows,torch::Tensor present,
    torch::Tensor bptr,torch::Tensor brows,torch::Tensor reward,
    torch::Tensor valid_neuron,torch::Tensor valid_edge,
    std::vector<int64_t> modes,int64_t start,int64_t substeps,bool budget_enabled,
    std::vector<double> constants)"""

CUDA_SOURCE=r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <climits>
#include <cmath>
"""+projection_kernel()+r"""
#define RN_EXP(x) expf(x)
struct NeuralShape {int64_t n,d,t,sub,start,e;};
struct NeuralConstants {float de,di,er,ir,dt;};
struct LearningConstants {float da,dp,de,ap,am,lr,lo,hi,budget,tolerance;};
struct Arrival {float e,h;bool ok;};
__global__ void integrate_step(float* state,const float* drive,const float* params,
    float* pe,float* pi,bool* spikes,float* trace,bool* ok,
    NeuralShape s,NeuralConstants c,int t){
    int64_t i=int64_t(blockIdx.x)*blockDim.x+threadIdx.x;
    if(i>=s.n)return;
    int64_t slot=(s.start+t)%s.d,idx=slot*s.n+i;
    Arrival a={pe[idx],pi[idx],isfinite(pe[idx])&&isfinite(pi[idx])&&pe[idx]>=0&&pi[idx]>=0};
    pe[idx]=0.0f;pi[idx]=0.0f;
"""+native_neural_math()+r"""
    int64_t out=t*s.n+i,stride=s.t*s.n;
    trace[out]=v;trace[stride+out]=w;trace[2*stride+out]=ec;trace[3*stride+out]=ic;
    spikes[out]=emitted;
    ok[i]=ok[i]&&a.ok&&isfinite(v)&&isfinite(w)&&isfinite(ge)&&isfinite(gi)&&
        ge>=0.0f&&gi>=0.0f&&isfinite(ec)&&isfinite(ic)&&isfinite(total);
}
__device__ float clip_local(float x,float lo,float hi){
    return x<lo?lo:(x>hi?hi:x);
}
__global__ void update_edge(const bool* sp,const bool* history,float* arrival,const float* post,
    float* weights,float* eligibility,const float* original,const int64_t* source,const int64_t* target,
    const int64_t* delay,const bool* inhibitory,const float* reward,bool* valid,
    NeuralShape s,LearningConstants c,int t,int mode){
    int64_t j=int64_t(blockIdx.x)*blockDim.x+threadIdx.x;
    if(j>=s.e)return;
    int64_t i=source[j],k=target[j],d=delay[j];
    if(i<0||i>=s.n||k<0||k>=s.n||d<1||d>s.d){valid[j]=false;return;}
    int64_t slot=(s.start+t+s.d-d)%s.d;
    float event=float(history[slot*s.n+i]);
    float a=arrival[j]*c.da,p=post[k]*c.dp;
    float delta=((c.ap*a)*float(sp[t*s.n+k]))-((c.am*p)*event);
    float ar=a+event;
    arrival[j]=ar;
    bool ok=isfinite(delta)&&isfinite(ar)&&ar>=0;
    bool inh=inhibitory[j];
    if(mode==0){
        float w=inh?weights[j]:clip_local(weights[j]+delta,c.lo,c.hi);
        weights[j]=w;
        ok=ok&&isfinite(w)&&(inh?w==original[j]:(w>=c.lo&&w<=c.hi));
    }else{
        float el=inh?0.0f:(eligibility[j]*c.de)+delta;
        eligibility[j]=el;
        ok=ok&&isfinite(el)&&(!inh||el==0.0f);
        if(mode==2){
            float change=(c.lr*reward[t])*el;
            float w=inh?weights[j]:clip_local(weights[j]+change,c.lo,c.hi);
            weights[j]=w;
            ok=ok&&isfinite(change)&&isfinite(w)&&(inh?w==original[j]:(w>=c.lo&&w<=c.hi));
        }
        // Mode 1 inherits the prior checked unchanged weight/budget state.
    }
    valid[j]=valid[j]&&ok;
}
__global__ void advance_post_history(const bool* sp,bool* history,float* post,bool* ok,
    NeuralShape s,LearningConstants c,int t){
    int64_t i=int64_t(blockIdx.x)*blockDim.x+threadIdx.x;
    if(i>=s.n)return;
    bool emitted=sp[t*s.n+i];
    float p=(post[i]*c.dp)+float(emitted);
    post[i]=p;
    history[((s.start+t)%s.d)*s.n+i]=emitted;
    ok[i]=ok[i]&&isfinite(p)&&p>=0;
}
__global__ void apply_budget(float* weights,const float* original,const bool* inhibitory,
    const int64_t* target,const int* ptr,const int* rows,const float* reward,bool* valid,
    NeuralShape s,LearningConstants c,int t){
    int64_t i=int64_t(blockIdx.x)*blockDim.x+threadIdx.x;
    if(i>=s.n)return;
    int begin=ptr[i],end=ptr[i+1];
    if(begin<0||end<begin||end>s.e){valid[i]=false;return;}
    float total=0.0f;
    for(int j=begin;j<end;++j){
        int row=rows[j];
        if(row<0||row>=s.e||target[row]!=i){valid[i]=false;return;}
        total=total+(inhibitory[row]?0.0f:weights[row]);
    }
    bool ok=isfinite(total);
    float factor=(total>c.budget&&reward[t]!=0.0f)?c.budget/(total>0?total:1.0f):1.0f;
    float result=0.0f;
    for(int j=begin;j<end;++j){
        int row=rows[j];bool inh=inhibitory[row];
        float w=inh?weights[row]:weights[row]*factor;
        weights[row]=w;
        ok=ok&&isfinite(w)&&(inh?w==original[row]:(w>=c.lo&&w<=c.hi));
        result=result+(inh?0.0f:w);
    }
    valid[i]=valid[i]&&ok&&isfinite(result)&&(result-c.budget<=c.tolerance);
}
"""+SIGNATURE+r"""{
    TORCH_CHECK(drive.is_cuda()&&drive.dim()==3&&drive.size(1)==1&&pe.dim()==3&&weights.dim()==2&&
        key.dim()==1,"native learning chunk requires batch-one CUDA");
    auto device=drive.device();
    int64_t n=drive.size(2),t=drive.size(0),d=pe.size(0),e=weights.size(1),slots=key.numel();
    TORCH_CHECK(n>0&&n<=1048576&&t>0&&t<=1000000&&n*t*4<INT_MAX&&d>0&&d<=1024&&
        n*d*2<INT_MAX&&substeps>0&&substeps<=1000000&&start>=0&&start<d&&e>=0&&e<INT_MAX&&
        slots>0&&slots<INT_MAX,"native learning chunk dimension bounds");
    TORCH_CHECK(modes.size()==size_t(t)&&constants.size()==15,"native learning schedule/constants mismatch");
    bool reward_mode=modes[0]!=0;
    for(int64_t m:modes)TORCH_CHECK(m>=0&&m<=2&&((m!=0)==reward_mode),"native learning mode mismatch");
    TORCH_CHECK(!budget_enabled||reward_mode,"budget requires reward learning");
    for(double x:constants)TORCH_CHECK(std::isfinite(float(x)),"native learning constant not representable");
    NeuralConstants nc={float(constants[0]),float(constants[1]),float(constants[2]),float(constants[3]),float(constants[4])};
    LearningConstants lc={float(constants[5]),float(constants[6]),float(constants[7]),float(constants[8]),float(constants[9]),
        float(constants[10]),float(constants[11]),float(constants[12]),float(constants[13]),float(constants[14])};
    TORCH_CHECK(!budget_enabled||lc.budget>0,"invalid native budget");
    check_projection_tensor(state,{4,n},at::kFloat,device);
    check_projection_tensor(drive,{t,1,n},at::kFloat,device);
    check_projection_tensor(params,{10,n},at::kFloat,device);
    check_projection_tensor(pe,{d,1,n},at::kFloat,device);check_projection_tensor(pi,{d,1,n},at::kFloat,device);
    TORCH_CHECK(pe.data_ptr()!=pi.data_ptr(),"native learning rings must be independent");
    check_projection_tensor(spikes,{t,1,n},at::kBool,device);
    check_projection_tensor(trace,{4,t,1,n},at::kFloat,device);
    check_projection_tensor(arrival,{1,e},at::kFloat,device);check_projection_tensor(post,{1,n},at::kFloat,device);
    check_projection_tensor(weights,{1,e},at::kFloat,device);check_projection_tensor(history,{d,1,n},at::kBool,device);
    if(reward_mode)check_projection_tensor(eligibility,{1,e},at::kFloat,device);
    else check_projection_tensor(eligibility,{0},at::kFloat,device);
    check_projection_tensor(original,{e},at::kFloat,device);check_projection_tensor(source,{e},at::kLong,device);
    check_projection_tensor(target,{e},at::kLong,device);check_projection_tensor(delay,{e},at::kLong,device);
    check_projection_tensor(inhibitory,{e},at::kBool,device);
    check_projection_tensor(ptr,{(n+31)/32+1},at::kInt,device);check_projection_tensor(degree,{n},at::kInt,device);
    check_projection_tensor(key,{slots},at::kInt,device);check_projection_tensor(rows,{slots},at::kInt,device);
    check_projection_tensor(present,{2*d},at::kBool,device);
    check_projection_tensor(bptr,{n+1},at::kInt,device);check_projection_tensor(brows,{e},at::kInt,device);
    check_projection_tensor(reward,{t,1},at::kFloat,device);
    check_projection_tensor(valid_neuron,{n},at::kBool,device);check_projection_tensor(valid_edge,{e},at::kBool,device);
    c10::cuda::CUDAGuard guard(device);
    auto stream=at::cuda::getCurrentCUDAStream();
    NeuralShape s={n,d,t,substeps,start,e};
    int threads=128,edge_threads=256;
    for(int step=0;step<t;++step){
        int mode=int(modes[step]);
        integrate_step<<<(n+threads-1)/threads,threads,0,stream>>>(
            state.data_ptr<float>(),drive.data_ptr<float>(),params.data_ptr<float>(),
            pe.data_ptr<float>(),pi.data_ptr<float>(),spikes.data_ptr<bool>(),trace.data_ptr<float>(),
            valid_neuron.data_ptr<bool>(),s,nc,step);
        C10_CUDA_KERNEL_LAUNCH_CHECK();
        EmitShape es={1,n,e,d,slots,(start+step)%d};
        emit_project<<<(n+threads-1)/threads,threads,0,stream>>>(
            spikes.data_ptr<bool>()+step*n,weights.data_ptr<float>(),ptr.data_ptr<int>(),
            degree.data_ptr<int>(),key.data_ptr<int>(),rows.data_ptr<int>(),present.data_ptr<bool>(),
            pe.data_ptr<float>(),pi.data_ptr<float>(),valid_neuron.data_ptr<bool>(),es);
        C10_CUDA_KERNEL_LAUNCH_CHECK();
        if(e){
            update_edge<<<(e+edge_threads-1)/edge_threads,edge_threads,0,stream>>>(
                spikes.data_ptr<bool>(),history.data_ptr<bool>(),arrival.data_ptr<float>(),post.data_ptr<float>(),
                weights.data_ptr<float>(),eligibility.data_ptr<float>(),original.data_ptr<float>(),
                source.data_ptr<int64_t>(),target.data_ptr<int64_t>(),delay.data_ptr<int64_t>(),
                inhibitory.data_ptr<bool>(),reward.data_ptr<float>(),valid_edge.data_ptr<bool>(),s,lc,step,mode);
            C10_CUDA_KERNEL_LAUNCH_CHECK();
        }
        // The edge rule reads the old post trace and old ring entry; only
        // the subsequent kernel advances them after every edge is complete.
        advance_post_history<<<(n+threads-1)/threads,threads,0,stream>>>(
            spikes.data_ptr<bool>(),history.data_ptr<bool>(),post.data_ptr<float>(),valid_neuron.data_ptr<bool>(),s,lc,step);
        C10_CUDA_KERNEL_LAUNCH_CHECK();
        if(budget_enabled&&mode==2){
            apply_budget<<<(n+threads-1)/threads,threads,0,stream>>>(
                weights.data_ptr<float>(),original.data_ptr<float>(),inhibitory.data_ptr<bool>(),target.data_ptr<int64_t>(),
                bptr.data_ptr<int>(),brows.data_ptr<int>(),reward.data_ptr<float>(),valid_neuron.data_ptr<bool>(),s,lc,step);
            C10_CUDA_KERNEL_LAUNCH_CHECK();
        }
    }
}
"""


def inactive_projection_source(source):
    """Skip inactive weight loads, retaining all bounds and prior validity.

    The outer checkpoint validates initial weights; every changed edge is
    checked before the next emission (and the cumulative flag never clears).
    Zero reward inherits the prior state. For a valid nonnegative finite
    weight, 0*w is signed zero; adding it to a fresh +0 or positive group
    sum has no effect. An invalid prior state still rejects the whole chunk.
    """
    anchor="""            float w=weights[b*s.e+row];
            sum=sum+float(sp[b*s.n+source])*w;"""
    if source.count(anchor)!=1:
        raise RuntimeError("dynamic projection multiply anchor changed")
    return source.replace(anchor,"            if(sp[b*s.n+source])sum=sum+weights[b*s.e+row];")


def compact_learning_indices_source(source):
    """Narrow only the checked canonical edge index loads, not arithmetic."""
    changes=(
        ("const int64_t* source","const int32_t* source",1),
        ("const int64_t* target","const int32_t* target",2),
        ("const int64_t* delay","const int32_t* delay",1),
        ("source.data_ptr<int64_t>()","source.data_ptr<int32_t>()",1),
        ("target.data_ptr<int64_t>()","target.data_ptr<int32_t>()",2),
        ("delay.data_ptr<int64_t>()","delay.data_ptr<int32_t>()",1),
        ("check_projection_tensor(source,{e},at::kLong,device)","check_projection_tensor(source,{e},at::kInt,device)",1),
        ("check_projection_tensor(target,{e},at::kLong,device)","check_projection_tensor(target,{e},at::kInt,device)",1),
        ("check_projection_tensor(delay,{e},at::kLong,device)","check_projection_tensor(delay,{e},at::kInt,device)",1),
    )
    for old,new,count in changes:
        if source.count(old)!=count:
            raise RuntimeError("native compact learning index anchor changed")
        source=source.replace(old,new)
    return source


def checked_int32_learning_index(values,lower,upper):
    """Check the canonical domain before narrowing, including empty layouts."""
    if values.dtype!=torch.int64 or values.ndim!=1 or not 0<=lower<=upper<2**31:
        raise ValueError("unsupported compact learning index domain")
    if not bool(((values>=lower)&(values<=upper)).all()):
        raise ValueError("compact learning index outside canonical bounds")
    narrowed=values.to(dtype=torch.int32).contiguous()
    if not torch.equal(narrowed.to(dtype=torch.int64),values):
        raise ValueError("compact learning index roundtrip failed")
    return narrowed


@lru_cache(maxsize=4)
def build_chunk(skip_inactive_projection=False,compact_indices=False,four_delay_projection=False,budget_identity=False,budget_identity_profile=False):
    if type(budget_identity) is not bool or type(budget_identity_profile) is not bool:
        raise TypeError("budget identity options must be boolean")
    if four_delay_projection and budget_identity:
        raise ValueError("projection and budget experiments must not be stacked")
    if budget_identity and (not skip_inactive_projection or compact_indices):
        raise ValueError("budget identity requires active noncompact CUDA learning")
    if budget_identity_profile and not budget_identity:
        raise ValueError("budget diagnostic requires identity path")
    from torch.utils.cpp_extension import load_inline
    os.environ.setdefault("MAX_JOBS","1")
    source=inactive_projection_source(CUDA_SOURCE) if skip_inactive_projection else CUDA_SOURCE
    if compact_indices:source=compact_learning_indices_source(source)
    if type(four_delay_projection) is not bool:
        raise TypeError("four_delay_projection must be boolean")
    if four_delay_projection:
        if not skip_inactive_projection or compact_indices:
            raise ValueError("four-delay projection requires existing active noncompact CUDA learning")
        from evaluation.native_cuda_four_delay_projection import four_delay_active_projection_source
        source=four_delay_active_projection_source(source)
    signature=SIGNATURE
    if budget_identity:
        from evaluation.native_cuda_budget_identity import budget_identity_source,budget_profile_source
        source=budget_identity_source(source)
        if budget_identity_profile:
            source,signature=budget_profile_source(source,signature)
    name="connectome_native_cuda_learning_chunk_v1"+("_active" if skip_inactive_projection else "")+("_i32" if compact_indices else "")+("_emit_four_delay" if four_delay_projection else "")+("_budget_identity" if budget_identity else "")+("_profile" if budget_identity_profile else "")
    return load_inline(name=name,cpp_sources=signature+";",
        cuda_sources=source,functions=["native_learning_chunk"],with_cuda=True,
        extra_cflags=["-O3","-ffp-contract=off","-fno-fast-math"],
        extra_cuda_cflags=["-O3","--fmad=false","--prec-div=true","--ftz=false"],verbose=False)


class NativeCudaChunkLearningCircuit(PreparedLearningCircuit):
    """Opt-in batch-one CUDA full chunk; all existing boundary checks remain."""
    def __init__(self,config,*,skip_zero_reward=True,skip_inactive_projection=False,compact_indices=False,four_delay_projection=False,budget_identity=False,budget_identity_profile=False):
        if type(skip_inactive_projection) is not bool or type(compact_indices) is not bool:
            raise TypeError("native index/projection options must be boolean")
        if type(four_delay_projection) is not bool:
            raise TypeError("four_delay_projection must be boolean")
        if type(budget_identity) is not bool or type(budget_identity_profile) is not bool:
            raise TypeError("budget identity options must be boolean")
        if four_delay_projection and budget_identity:
            raise ValueError("projection and budget experiments must not be stacked")
        if budget_identity and (not skip_inactive_projection or compact_indices):
            raise ValueError("budget identity requires active noncompact CUDA learning")
        if budget_identity_profile and (not budget_identity or not skip_zero_reward):
            raise ValueError("budget diagnostic requires identity path and zero reward skip")
        if four_delay_projection and (not skip_inactive_projection or compact_indices or config.max_delay!=4):
            raise ValueError("specialized projection requires active noncompact four-delay learning")
        self._four_delay_projection=four_delay_projection
        self._budget_identity=budget_identity
        self._budget_identity_profile=budget_identity_profile
        self.last_budget_identity_profile=None
        if config.connectivity.device.type!="cuda" or config.connectivity.dtype!=torch.float32:
            raise ValueError("native complete learning requires actual FP32 CUDA")
        super().__init__(config,skip_zero_reward=skip_zero_reward)
        g,p=self._learner.graph,self._learner.config
        self._native_layout=projection_layout(g,self._config.delay_steps,self._config.max_delay)
        self._budget_layout=budget_layout(g)
        self._native_delay=torch.tensor(self._learner.delays,dtype=torch.int64,device=g.device)
        self._native_compact_endpoints=()
        if compact_indices:
            self._native_compact_endpoints=(
                checked_int32_learning_index(g.pre_indices,0,g.n_pre-1),
                checked_int32_learning_index(g.post_indices,0,g.n_post-1),
            )
            self._native_delay=checked_int32_learning_index(self._native_delay,1,self._config.max_delay)
        self._native_layout_guard=tuple(t.clone() for t in (*self._native_layout,*self._budget_layout,
            self._native_delay,*self._native_compact_endpoints))
        self._native_table=torch.stack([getattr(self._parameters,f.name) for f in fields(AdExParameters)]).contiguous()
        self._table_guard=self._native_table.clone()
        c=self._config.conductance
        reward=isinstance(self._learner,DelayedThreeFactorSTDP)
        rp=self._learner.reward_parameters if reward else None
        self._native_budget=reward and self._learner.budget is not None
        if budget_identity and not self._native_budget:
            raise ValueError("budget identity requires full competitive learning")
        budget=float(self._learner.budget) if self._native_budget else 0.
        dt=self._config.dt_ms
        self._constants=(float(self._decay_exc),float(self._decay_inh),c.excitatory_reversal_mV,c.inhibitory_reversal_mV,
            dt/self._config.substeps,math.exp(-dt/p.tau_plus_ms),math.exp(-dt/p.tau_minus_ms),
            math.exp(-dt/rp.tau_eligibility_ms) if reward else 1.,p.a_plus,p.a_minus,
            rp.learning_rate if reward else 0.,p.weight_min,p.weight_max,budget,budget*(16*torch.finfo(torch.float32).eps))
        if not all(math.isfinite(x) and abs(x)<=torch.finfo(torch.float32).max for x in self._constants):
            raise ValueError("native learning constants not representable")
        self._native_chunk=build_chunk(skip_inactive_projection,compact_indices,four_delay_projection,budget_identity,budget_identity_profile)
        self.last_native_host_calls=0
        self.last_native_dispatches=0
        self.native_chunk_calls=0
        self.native_steps=0

    def _run_tensor_chunk(self,current_pA,neural,syn,pending_exc,pending_inh,plasticity,*,start,modulator,reward_active):
        steps,batch,n=current_pA.shape
        rings=pending_exc.shape[0]
        if batch!=1 or n*steps*4>=2**31:raise ValueError("native complete learning batch one/int32 bounds")
        g=self._config.connectivity
        reward=isinstance(self._learner,DelayedThreeFactorSTDP)
        modes=[(1 if reward_active is not None and not reward_active[i] else 2) if reward else 0
               for i in range(steps)]
        layout_ok=torch.stack(tuple((t==u).all() for t,u in zip(
            (*self._native_layout,*self._budget_layout,self._native_delay,*self._native_compact_endpoints),
            self._native_layout_guard,strict=True))).all()
        layout_ok=layout_ok & (self._native_table==self._table_guard).all() & (torch.signbit(self._native_table)==torch.signbit(self._table_guard)).all()
        # Never mutate checkpoint input; all mutable tensors here have private storage.
        state=torch.cat((neural.voltage_mV,neural.adaptation_pA,syn.excitatory_nS,syn.inhibitory_nS)).contiguous()
        pe=pending_exc.contiguous();pi=pending_inh.contiguous()
        ar=plasticity.arrival_trace.contiguous().clone();post=plasticity.post_trace.contiguous().clone()
        weights=plasticity.weights_nS.contiguous().clone();history=plasticity.spike_history.contiguous().clone()
        el=plasticity.eligibility.contiguous().clone() if reward else current_pA.new_empty((0,))
        signal=modulator.contiguous() if reward else current_pA.new_zeros((steps,1))
        out=current_pA.new_empty((4,steps,1,n));spikes=torch.empty((steps,1,n),device=g.device,dtype=torch.bool)
        vn=torch.ones(n,device=g.device,dtype=torch.bool);ve=torch.ones(g.edge_count,device=g.device,dtype=torch.bool)
        profile_extra=()
        if self._budget_identity_profile:
            self.last_budget_identity_profile=None
            if steps>32:raise ValueError("budget diagnostic chunk exceeds 32 steps")
            budget_flags=torch.zeros((steps,n),device=g.device,dtype=torch.uint8)
            profile_extra=(budget_flags,)
        endpoints=self._native_compact_endpoints or (g.pre_indices.contiguous(),g.post_indices.contiguous())
        self._native_chunk.native_learning_chunk(state,current_pA.contiguous(),self._native_table,pe,pi,spikes,out,
            ar,post,weights,history,el,g.weights_nS.contiguous(),*endpoints,
            self._native_delay,g.is_inhibitory.contiguous(),*self._native_layout,*self._budget_layout,signal,vn,ve,
            modes,start%rings,self._config.substeps,self._native_budget,list(self._constants),*profile_extra)
        if self._budget_identity_profile:
            from evaluation.native_cuda_budget_identity import summarize_counts
            flags=budget_flags.cpu()
            a,b=flags==1,flags==2
            ptr=self._budget_layout[0].cpu().to(torch.int64)
            degree=ptr[1:]-ptr[:-1]
            self.last_budget_identity_profile=summarize_counts(
                a.sum(1).tolist(),b.sum(1).tolist(),(flags!=0).sum(1).tolist(),
                (a*degree).sum(1).tolist(),(b*degree).sum(1).tolist(),
                [m==2 for m in modes],n,g.edge_count)
        self.last_native_host_calls=1
        self.last_native_dispatches=steps*(3+int(g.edge_count>0))+sum(self._native_budget and m==2 for m in modes)
        self.native_chunk_calls+=1;self.native_steps+=steps
        v,w,e,i=out.unbind(0)
        neural=AdExState(state[0:1],state[1:2]);syn=ConductanceState(state[2:3],state[3:4])
        plasticity=(DelayedThreeFactorSTDPState(ar,post,weights,history,el) if reward else
                    DelayedPairSTDPState(ar,post,weights,history))
        valid=layout_ok&vn.all()&ve.all()&torch.isfinite(pe).all()&torch.isfinite(pi).all()&(pe>=0).all()&(pi>=0).all()
        return v,w,spikes,e,i,neural,syn,pe,pi,plasticity,valid
