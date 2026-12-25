"""Opt-in CUDA edge-local plasticity, preserving prepared circuit contracts.

The native step fuses arrival/post trace decay, pair delta, eligibility and
pre-budget weight update. The original budget reduction, every state check,
and all recurrent checkpoint/transaction checks remain authoritative.
"""
from contextlib import nullcontext
from functools import lru_cache
import math
import os
import torch

from core.compiled_plasticity import plasticity_valid
from core.delayed_pair_stdp import DelayedPairSTDPState
from core.delayed_three_factor_stdp import DelayedThreeFactorSTDP, DelayedThreeFactorSTDPState
from core.prepared_heterogeneous_circuit import PreparedLearningCircuit

SIGNATURE = """std::vector<torch::Tensor> local_update(
    torch::Tensor emitted,torch::Tensor history,torch::Tensor arrival,
    torch::Tensor post,torch::Tensor weights,torch::Tensor eligibility,
    torch::Tensor source,torch::Tensor target,torch::Tensor delay,
    torch::Tensor inhibitory,torch::Tensor modulator,
    int64_t slot,int64_t mode,double da,double dp,double de,
    double ap,double am,double lr,double lo,double hi)"""

CUDA_SOURCE = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <climits>
#include <cmath>
struct Shape {int64_t b,n,e,d,slot; int mode;};
struct Constants {float da,dp,de,ap,am,lr,lo,hi;};
void check_local_tensor(torch::Tensor t,at::IntArrayRef shape,at::ScalarType dtype,c10::Device device){
    TORCH_CHECK(t.device()==device && t.scalar_type()==dtype &&
        t.sizes()==shape && t.is_contiguous(),"native local tensor metadata mismatch");
}
__device__ float bounded(float v,float lo,float hi){
    // Ordered comparisons preserve NaN for the subsequent validity check.
    return v<lo?lo:(v>hi?hi:v);
}
__global__ void post_kernel(const bool* spikes,const float* post,float* out,Shape s,Constants c){
    int64_t j=int64_t(blockIdx.x)*blockDim.x+threadIdx.x;
    if(j<s.b*s.n)out[j]=(post[j]*c.dp)+float(spikes[j]);
}
__global__ void edge_kernel(const bool* spikes,const bool* history,
    const float* arrival,const float* post,const float* weights,const float* eligibility,
    const int64_t* source,const int64_t* target,const int64_t* delay,const bool* inhibitory,
    const float* mod,float* ar,float* el,float* w,bool* delta_ok,bool* change_ok,
    Shape s,Constants c){
    int64_t j=int64_t(blockIdx.x)*blockDim.x+threadIdx.x;
    if(j>=s.b*s.e)return;
    int64_t row=j%s.e,batch=j/s.e,i=source[row],k=target[row],d=delay[row];
    if(i<0||i>=s.n||k<0||k>=s.n||d<1||d>s.d){
        ar[j]=NAN;if(s.mode!=0)el[j]=NAN;if(s.mode!=1)w[j]=NAN;
        delta_ok[j]=false;change_ok[j]=false;return;
    }
    int64_t oldslot=(s.slot+s.d-d)%s.d;
    float event=float(history[(oldslot*s.b+batch)*s.n+i]);
    int64_t t=batch*s.n+k;
    float a=arrival[j]*c.da,p=post[t]*c.dp;
    float delta=((c.ap*a)*float(spikes[t]))-((c.am*p)*event);
    ar[j]=a+event;
    delta_ok[j]=isfinite(delta);
    change_ok[j]=true;
    if(s.mode==0){
        w[j]=inhibitory[row]?weights[j]:bounded(weights[j]+delta,c.lo,c.hi);
    }else{
        float q=inhibitory[row]?0.0f:(eligibility[j]*c.de)+delta;
        el[j]=q;
        if(s.mode==2){
            float change=(c.lr*mod[batch])*q;
            change_ok[j]=isfinite(change);
            w[j]=inhibitory[row]?weights[j]:bounded(weights[j]+change,c.lo,c.hi);
        }
    }
}
"""+SIGNATURE+r"""{
    TORCH_CHECK(emitted.is_cuda()&&emitted.dim()==2&&arrival.dim()==2&&history.dim()==3,
        "native local requires CUDA ordered tensors");
    auto device=emitted.device();
    int64_t b=emitted.size(0),n=emitted.size(1),e=arrival.size(1),d=history.size(0);
    TORCH_CHECK(b>0&&n>0&&e>=0&&d>0&&slot>=0&&slot<d&&mode>=0&&mode<=2,
        "invalid native local dimensions");
    // Existing learner limits are checked by the enclosing transaction;
    // independent launch/index bounds never increase that state limit.
    TORCH_CHECK(n<=INT_MAX&&e<=INT_MAX&&b<=INT_MAX&&d<=INT_MAX&&
        b*n<=INT_MAX&&b*e<=INT_MAX&&d<=INT_MAX/(b*n),"native local launch too large");
    check_local_tensor(emitted,{b,n},at::kBool,device);check_local_tensor(history,{d,b,n},at::kBool,device);
    check_local_tensor(arrival,{b,e},at::kFloat,device);check_local_tensor(post,{b,n},at::kFloat,device);
    check_local_tensor(weights,{b,e},at::kFloat,device);
    check_local_tensor(source,{e},at::kLong,device);check_local_tensor(target,{e},at::kLong,device);
    check_local_tensor(delay,{e},at::kLong,device);check_local_tensor(inhibitory,{e},at::kBool,device);
    if(mode==0)check_local_tensor(eligibility,{0},at::kFloat,device);
    else check_local_tensor(eligibility,{b,e},at::kFloat,device);
    check_local_tensor(modulator,{b},at::kFloat,device);
    Constants c={float(da),float(dp),float(de),float(ap),float(am),float(lr),float(lo),float(hi)};
    TORCH_CHECK(std::isfinite(c.da)&&std::isfinite(c.dp)&&std::isfinite(c.de)&&
        std::isfinite(c.ap)&&std::isfinite(c.am)&&std::isfinite(c.lr)&&
        std::isfinite(c.lo)&&std::isfinite(c.hi),"native local constants not representable");
    c10::cuda::CUDAGuard guard(device);
    auto stream=at::cuda::getCurrentCUDAStream();
    auto ar=torch::empty_like(arrival),p=torch::empty_like(post);
    auto el=mode==0?eligibility:torch::empty_like(eligibility);
    auto w=mode==1?weights:torch::empty_like(weights);
    auto valid=torch::empty({b,e},emitted.options());
    auto change=torch::empty_like(valid);
    Shape s={b,n,e,d,slot,int(mode)};
    int threads=256;
    post_kernel<<<(b*n+threads-1)/threads,threads,0,stream>>>(
        emitted.data_ptr<bool>(),post.data_ptr<float>(),p.data_ptr<float>(),s,c);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    if(e){
        edge_kernel<<<(b*e+threads-1)/threads,threads,0,stream>>>(
            emitted.data_ptr<bool>(),history.data_ptr<bool>(),arrival.data_ptr<float>(),post.data_ptr<float>(),
            weights.data_ptr<float>(),eligibility.data_ptr<float>(),source.data_ptr<int64_t>(),
            target.data_ptr<int64_t>(),delay.data_ptr<int64_t>(),inhibitory.data_ptr<bool>(),
            modulator.data_ptr<float>(),ar.data_ptr<float>(),el.data_ptr<float>(),w.data_ptr<float>(),
            valid.data_ptr<bool>(),change.data_ptr<bool>(),s,c);
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    }
    return {ar,p,w,el,valid,change};
}
"""

@lru_cache(maxsize=1)
def build_local():
    from torch.utils.cpp_extension import load_inline
    os.environ.setdefault("MAX_JOBS","1")
    return load_inline(name="connectome_native_cuda_learning_v1",cpp_sources=SIGNATURE+";",
        cuda_sources=CUDA_SOURCE,functions=["local_update"],with_cuda=True,
        extra_cflags=["-O3","-ffp-contract=off","-fno-fast-math"],
        extra_cuda_cflags=["-O3","--fmad=false","--prec-div=true","--ftz=false"],verbose=False)


class NativeCudaLocalPlasticity:
    """Private prepared learner adapter. No change to checkpoint layout."""
    arrival_layout=None
    eligibility_layout=None
    fused_validation="reference"
    backend_compile_calls={}

    def __init__(self,learner,dt_ms):
        g,p=learner.graph,learner.config
        if g.device.type!="cuda" or g.dtype!=torch.float32:
            raise ValueError("native local learning requires actual FP32 CUDA")
        reward=isinstance(learner,DelayedThreeFactorSTDP)
        rp=learner.reward_parameters if reward else None
        self.constants=(math.exp(-dt_ms/p.tau_plus_ms),math.exp(-dt_ms/p.tau_minus_ms),
            math.exp(-dt_ms/rp.tau_eligibility_ms) if reward else 1.,
            p.a_plus,p.a_minus,rp.learning_rate if reward else 0.,p.weight_min,p.weight_max)
        if not all(math.isfinite(x) and abs(x)<=torch.finfo(torch.float32).max for x in self.constants):
            raise ValueError("native local constants not representable")
        self.learner=learner
        self.reward_mode=reward
        self.delay=torch.tensor(learner.delays,device=g.device,dtype=torch.int64)
        self._delay_guard=self.delay.clone()
        self.native=build_local()
        self.native_step_calls=0

    def guard(self):
        # One chunk-boundary check; never accept a changed private delay map.
        if not torch.equal(self.delay,self._delay_guard):
            raise ValueError("native local delay map changed")
        return nullcontext()

    def step(self,emitted,state,*,logical_step,modulator,zero_reward):
        g=self.learner.graph
        mode=(1 if zero_reward else 2) if self.reward_mode else 0
        signal=state.weights_nS.new_zeros(emitted.shape[0]) if modulator is None else modulator
        eligibility=state.eligibility if self.reward_mode else state.weights_nS.new_empty((0,))
        slot=logical_step%self.learner.max_delay
        # Read old history first, then write emitted spikes on the same stream.
        ar,post,weights,el,delta_ok,change_ok=self.native.local_update(
            emitted.contiguous(),state.spike_history.contiguous(),state.arrival_trace.contiguous(),
            state.post_trace.contiguous(),state.weights_nS.contiguous(),eligibility.contiguous(),
            g.pre_indices.contiguous(),g.post_indices.contiguous(),self.delay,g.is_inhibitory.contiguous(),
            signal.contiguous(),slot,mode,*self.constants)
        history=state.spike_history.clone()
        history[slot]=emitted
        self.native_step_calls+=1
        finite_delta=delta_ok.all()
        finite_change=change_ok.all()
        finite_budget=finite_delta.new_ones(())
        if mode==2 and self.learner.budget is not None:
            weights,finite_budget=self.learner._apply_budget_unchecked(weights,signal)
        updated=(DelayedThreeFactorSTDPState(ar,post,weights,history,el) if self.reward_mode
                 else DelayedPairSTDPState(ar,post,weights,history))
        checked=finite_delta & plasticity_valid(self.learner,updated,weights_changed=mode!=1)
        return updated,checked,finite_delta,finite_change,finite_budget


class NativeCudaLearningCircuit(PreparedLearningCircuit):
    """Opt-in recurrent circuit with exact native local learning operations."""
    def __init__(self,config,*,projection_mode="dense",dynamics_mode="eager",skip_zero_reward=True):
        if config.connectivity.device.type!="cuda" or config.connectivity.dtype!=torch.float32:
            raise ValueError("native local learning requires actual FP32 CUDA")
        if dynamics_mode=="compiled":
            raise ValueError("native local learning requires precise dynamics")
        super().__init__(config,projection_mode=projection_mode,dynamics_mode=dynamics_mode,
                         validation_mode="reference",skip_zero_reward=skip_zero_reward)
        self._compiled_learning=NativeCudaLocalPlasticity(self._learner,self._config.dt_ms)
