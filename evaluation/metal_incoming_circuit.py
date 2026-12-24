"""Isolated native Metal fixed-circuit step using incoming spike histories.

No production default. One kernel dispatch per outer step, plus one
checkpoint pending-ring reconstruction dispatch. Full outer traces retained.
"""
from __future__ import annotations

from dataclasses import fields
import os
import torch

from core.adaptive_dynamics import AdExParameters, AdExState, ConductanceState
from core.prepared_heterogeneous_circuit import PreparedFixedCircuit


METAL_SOURCE = r"""
#include <metal_stdlib>
using namespace metal;
#pragma clang fp contract(off)

inline float2 arrivals(
    const device int* ptr, const device int* pre, const device int* key,
    const device float* weights, const device int* spikes,
    const device float* seed, int n, int rings, int slots, int steps,
    int t, int i) {
    int slot = (slots+t)%rings;
    float e = t<rings ? seed[slot*n+i] : 0.0f;
    float h = t<rings ? seed[(rings+slot)*n+i] : 0.0f;
    int j=ptr[i], end=ptr[i+1];
    while (j<end) {
        int k=key[j];
        int delay=rings-k/2;
        int emitted=t-delay;
        float sum=0.0f;
        do {
            if (emitted>=0 && emitted<steps) {
                sum=sum+float(spikes[emitted*n+pre[j]])*weights[j];
            }
            ++j;
        } while (j<end && key[j]==k);
        if (k%2==0) e=e+sum; else h=h+sum;
    }
    return float2(e,h);
}

kernel void adex_step(
    device float* state [[buffer(0)]],
    const device float* drive [[buffer(1)]],
    const device float* params [[buffer(2)]],
    const device int* ptr [[buffer(3)]],
    const device int* pre [[buffer(4)]],
    const device int* key [[buffer(5)]],
    const device float* weights [[buffer(6)]],
    const device float* seed [[buffer(7)]],
    device int* spikes [[buffer(8)]],
    device float* trace [[buffer(9)]],
    device int* valid [[buffer(10)]],
    constant int* shape [[buffer(11)]],
    constant float* constants [[buffer(12)]],
    constant int* time_step [[buffer(13)]],
    uint tid [[thread_position_in_grid]]) {
    int n=shape[0], rings=shape[1], start=shape[2], steps=shape[3], subs=shape[4];
    int t=time_step[0], i=int(tid);
    if(i>=n) return;
    float2 incoming=arrivals(ptr,pre,key,weights,spikes,seed,n,rings,start,steps,t,i);
    float v=state[i], w=state[n+i];
    float ge=state[2*n+i]*constants[0]+incoming.x;
    float gi=state[3*n+i]*constants[1]+incoming.y;
    float ec=ge*(constants[2]-v);
    float ic=gi*(constants[3]-v);
    float total=ec+ic, dt=constants[4], current=drive[t*n+i];
    float capacitance=params[i], leak=params[n+i], rest=params[2*n+i];
    float slope=params[3*n+i], threshold=params[4*n+i], cutoff=params[5*n+i];
    float reset=params[6*n+i], coupling=params[7*n+i], tau=params[8*n+i], adapt=params[9*n+i];
    bool emitted=false;
    for (int sub=0;sub<subs;++sub) {
        float exponent=clamp((v-threshold)/slope,-50.0f,20.0f);
        float exponential=(leak*slope)*precise::exp(exponent);
        float dv=(((-leak*(v-rest)+exponential)-w)+current+total)/capacitance;
        float dw=(coupling*(v-rest)-w)/tau;
        float candidate=v+dt*dv;
        w=w+dt*dw;
        bool crossing=!emitted && candidate>=cutoff;
        v=(emitted||crossing)?reset:candidate;
        if(crossing) w=w+adapt;
        emitted=emitted||crossing;
    }
    state[i]=v; state[n+i]=w; state[2*n+i]=ge; state[3*n+i]=gi;
    int offset=t*n+i, stride=steps*n;
    trace[offset]=v; trace[stride+offset]=w; trace[2*stride+offset]=ec; trace[3*stride+offset]=ic;
    spikes[offset]=int(emitted);
    valid[i]=int(bool(valid[i]) && isfinite(v) && isfinite(w)
        && isfinite(ge) && isfinite(gi) && ge>=0.0f && gi>=0.0f
        && isfinite(ec) && isfinite(ic) && isfinite(total));
}

kernel void pending_after(
    const device int* ptr [[buffer(0)]],
    const device int* pre [[buffer(1)]],
    const device int* key [[buffer(2)]],
    const device float* weights [[buffer(3)]],
    const device int* spikes [[buffer(4)]],
    const device float* seed [[buffer(5)]],
    device float* pending [[buffer(6)]],
    constant int* shape [[buffer(7)]],
    uint tid [[thread_position_in_grid]]) {
    int n=shape[0], rings=shape[1], start=shape[2], steps=shape[3];
    int flat=int(tid);
    if(flat>=n*rings) return;
    int i=flat%n, slot=flat/n;
    int first=(start+steps)%rings;
    int t=steps+(slot-first+rings)%rings;
    float2 a=arrivals(ptr,pre,key,weights,spikes,seed,n,rings,start,steps,t,i);
    pending[flat]=a.x; pending[n*rings+flat]=a.y;
}
"""


def incoming_layout(graph, delays, max_delay):
    # Stable original edge order within target/delay/polarity; descending
    # delay follows chronological emissions into each recipient slot.
    n=graph.n_post
    if n*max_delay*2 >= 2**31 or graph.edge_count >= 2**31:
        raise ValueError("native layout exceeds int32")
    pre=graph.pre_indices.cpu().long()
    post=graph.post_indices.cpu().long()
    group=(max_delay-torch.tensor(delays,dtype=torch.long))*2+graph.is_inhibitory.cpu().long()
    order=torch.argsort(post*(2*max_delay)+group,stable=True)
    ptr=torch.cat((torch.zeros(1,dtype=torch.long),torch.bincount(post,minlength=n).cumsum(0)))
    if graph.edge_count==0:
        # Metal buffers need nonempty storage; ptr is all zero so these
        # sentinels are never accessed and represent no edge.
        dummy=torch.zeros(1,device=graph.device,dtype=torch.int32)
        return ptr.to(graph.device,dtype=torch.int32),dummy,dummy.clone(),graph.weights_nS.new_zeros(1)
    return tuple(t.to(graph.device,dtype=torch.int32).contiguous() for t in
                 (ptr,pre[order],group[order]))+(graph.weights_nS.index_select(0,order.to(graph.device)).contiguous(),)


class MetalIncomingFixedCircuit(PreparedFixedCircuit):
    """Native MPS fixed batch-one with original transactional validation."""
    def __init__(self,config):
        if config.connectivity.device.type!="mps" or not torch.backends.mps.is_available():
            raise RuntimeError("actual MPS required")
        if config.connectivity.dtype!=torch.float32:
            raise ValueError("native Metal candidate requires float32")
        if not hasattr(torch.mps,"compile_shader"):
            raise RuntimeError("Metal shader API unavailable")
        if os.environ.get("PYTORCH_MPS_FAST_MATH","0")!="0":
            raise ValueError("fast math is not allowed for native precision candidate")
        super().__init__(config)
        self._incoming=self._make_incoming_layout(self._config.connectivity,self._config.delay_steps,self._config.max_delay)
        self._param_table=torch.stack([getattr(self._parameters,f.name) for f in fields(AdExParameters)]).contiguous()
        p=self._config.conductance
        scalars=self._param_table.new_tensor([p.excitatory_reversal_mV,p.inhibitory_reversal_mV,
                                              self._config.dt_ms/self._config.substeps])
        self._constants=torch.cat((self._decay_exc.reshape(1),self._decay_inh.reshape(1),scalars)).contiguous()
        self._library=torch.mps.compile_shader(self._shader_source())
        self.last_native_dispatches=0

    @staticmethod
    def _make_incoming_layout(graph,delays,max_delay):
        return incoming_layout(graph,delays,max_delay)

    @staticmethod
    def _shader_source():
        return METAL_SOURCE

    @staticmethod
    def _spike_history_dtype():
        return torch.int32

    @staticmethod
    def _retain_analog_trace():
        return True

    def _run_tensor_chunk(self,current_pA,neural,syn,pending_exc,pending_inh,plasticity,
                          *,start,modulator,reward_active):
        steps,batch,n=current_pA.shape
        rings=pending_exc.shape[0]
        if batch!=1 or n*steps*4>=2**31:
            raise ValueError("native Metal candidate batch one/int32 bounds")
        if plasticity is not None or modulator is not None or reward_active is not None:
            raise ValueError("native Metal candidate fixed weights only")
        if bool(torch.stack([torch.signbit(t).any() for t in (pending_exc,pending_inh)]).any()):
            raise ValueError("negative-zero pending checkpoint not supported")
        state=torch.cat((neural.voltage_mV,neural.adaptation_pA,syn.excitatory_nS,syn.inhibitory_nS)).contiguous()
        seed=torch.stack((pending_exc,pending_inh)).contiguous()
        shape=torch.tensor([n,rings,start%rings,steps,self._config.substeps],device=current_pA.device,dtype=torch.int32)
        times=torch.arange(steps,device=current_pA.device,dtype=torch.int32)
        spikes=torch.empty((steps,1,n),device=current_pA.device,dtype=self._spike_history_dtype())
        self.last_spike_history_bytes=spikes.numel()*spikes.element_size()
        # A spike-only shader does not write the trace buffer (a one-float
        # placeholder retains the existing Metal buffer ABI).
        trace=current_pA.new_empty((4,steps,1,n) if self._retain_analog_trace() else (1,))
        self.last_analog_trace_bytes=trace.numel()*trace.element_size()
        good=torch.ones(n,device=current_pA.device,dtype=torch.int32)
        drive=current_pA.contiguous()
        ptr,pre,key,weights=self._incoming
        for t in range(steps):
            self._library.adex_step(state,drive,self._param_table,ptr,pre,key,weights,seed,
                spikes,trace,good,shape,self._constants,times[t:t+1],
                threads=[n,1,1],group_size=[min(n,128),1,1])
        pending=torch.empty_like(seed)
        self._library.pending_after(ptr,pre,key,weights,spikes,seed,pending,shape,
            threads=[n*rings,1,1],group_size=[min(n*rings,128),1,1])
        self.last_native_dispatches=steps+1
        v,w,e,i=trace.unbind(0) if self._retain_analog_trace() else (None,None,None,None)
        neural=AdExState(state[0:1],state[1:2])
        syn=ConductanceState(state[2:3],state[3:4])
        valid=(good==1).all() & torch.isfinite(pending).all() & (pending>=0).all()
        return v,w,spikes.bool(),e,i,neural,syn,pending[0],pending[1],None,valid
