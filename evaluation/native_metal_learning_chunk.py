"""Opt-in Metal full recurrent learning, batch-one FP32.

Emission-time learned weights and old arrival/history ordering follow the
checked CUDA learning chunk. Separate Metal dispatches impose global ordering.
Full analog traces, canonical checkpoints and all validity gates are retained.
"""
from dataclasses import fields
from functools import lru_cache
import math
import os
import re

import torch
from core.adaptive_dynamics import AdExParameters,AdExState,ConductanceState
from core.delayed_pair_stdp import DelayedPairSTDPState
from core.delayed_three_factor_stdp import DelayedThreeFactorSTDP,DelayedThreeFactorSTDPState
from core.prepared_heterogeneous_circuit import PreparedLearningCircuit
from evaluation.native_cuda_dynamic_projection import projection_layout
from evaluation.native_cuda_learning_chunk import budget_layout,checked_int32_learning_index

METAL_SOURCE=r"""
#include <metal_stdlib>
using namespace metal;
#pragma clang fp contract(off)
kernel void integrate_step(
    device float* state [[buffer(0)]],
    const device float* drive [[buffer(1)]],
    const device float* params [[buffer(2)]],
    device float* pe [[buffer(3)]],device float* pi [[buffer(4)]],
    device uchar* spikes [[buffer(5)]],device float* trace [[buffer(6)]],
    device int* ok [[buffer(7)]],
    constant int* shape [[buffer(8)]],constant float* c [[buffer(9)]],
    constant int* time_step [[buffer(10)]],
    device uchar* history [[buffer(11)]],device float* post [[buffer(12)]],
    uint tid [[thread_position_in_grid]]) {
    int n=shape[0], d=shape[1], start=shape[2], steps=shape[3], subs=shape[4];
    int i=int(tid), t=time_step[0]; if(i>=n)return;
    // Previous rule and budget have completed globally before this dispatch.
    // Advance the old post/history only once per step; final step is flushed.
    if(t>0){
        uchar previous=spikes[(t-1)*n+i];
        float p=(post[i]*c[6])+float(previous);
        post[i]=p;history[((start+t-1)%d)*n+i]=previous;
        ok[i]=int(bool(ok[i])&&isfinite(p)&&p>=0.0f);
    }
    int slot=(start+t)%d,idx=slot*n+i;
    float ae=pe[idx],ai=pi[idx]; bool aok=isfinite(ae)&&isfinite(ai)&&ae>=0.0f&&ai>=0.0f;
    pe[idx]=0.0f;pi[idx]=0.0f;
    float v=state[i],w=state[n+i];
    float ge=state[2*n+i]*c[0]+ae,gi=state[3*n+i]*c[1]+ai;
    float ec=ge*(c[2]-v),ic=gi*(c[3]-v),total=ec+ic;
    float current=drive[t*n+i];
    float cap=params[i],leak=params[n+i],rest=params[2*n+i];
    float slope=params[3*n+i],threshold=params[4*n+i],cutoff=params[5*n+i];
    float reset=params[6*n+i],coupling=params[7*n+i],tau=params[8*n+i],adapt=params[9*n+i];
    bool emitted=false;
    for(int sub=0;sub<subs;++sub){
        float ex=clamp((v-threshold)/slope,-50.0f,20.0f);
        float exponential=(leak*slope)*precise::exp(ex);
        float dv=(((-leak*(v-rest)+exponential)-w)+current+total)/cap;
        float dw=(coupling*(v-rest)-w)/tau;
        float candidate=v+c[4]*dv;
        w=w+c[4]*dw;
        bool crossing=!emitted&&candidate>=cutoff;
        v=(emitted||crossing)?reset:candidate;
        if(crossing)w=w+adapt;
        emitted=emitted||crossing;
    }
    state[i]=v;state[n+i]=w;state[2*n+i]=ge;state[3*n+i]=gi;
    int out=t*n+i,stride=steps*n;
    trace[out]=v;trace[stride+out]=w;trace[2*stride+out]=ec;trace[3*stride+out]=ic;
    spikes[out]=uchar(emitted);
    ok[i]=int(bool(ok[i])&&aok&&isfinite(v)&&isfinite(w)&&isfinite(ge)&&isfinite(gi)&&
        ge>=0.0f&&gi>=0.0f&&isfinite(ec)&&isfinite(ic)&&isfinite(total));
}

kernel void emit_project(
    const device uchar* sp [[buffer(0)]],const device float* weights [[buffer(1)]],
    const device int* ptr [[buffer(2)]],const device int* degree [[buffer(3)]],
    const device int* key [[buffer(4)]],const device int* rows [[buffer(5)]],
    const device uchar* present [[buffer(6)]],
    device float* pe [[buffer(7)]],device float* pi [[buffer(8)]],
    device int* ok [[buffer(9)]],constant int* shape [[buffer(10)]],
    constant int* time_step [[buffer(11)]],uint tid [[thread_position_in_grid]]) {
    int n=shape[0],d=shape[1],start=shape[2],e=shape[5],slots=shape[6];
    int t=time_step[0],i=int(tid);if(i>=n)return;
    int block=i/32,lane=i%32,base=ptr[block],bound=ptr[block+1],end=degree[i],rank=0;
    if(base<0||bound<base||bound>slots||(bound-base)%32!=0||end<0||end>(bound-base)/32){
        ok[i]=0;return;
    }
    bool valid=true;
    for(int g=0;g<2*d;++g){
        float sum=0.0f;
        while(rank<end){
            int address=base+rank*32+lane,packed=key[address],group=packed>>20;
            if(packed<0||group<g||group>=2*d){ok[i]=0;return;}
            if(group>g)break;
            if(!present[g]){ok[i]=0;return;}
            int source=packed&1048575,row=rows[address];
            if(source<0||source>=n||row<0||row>=e){ok[i]=0;return;}
            if(sp[t*n+source])sum=sum+weights[row];
            ++rank;
        }
        if(present[g]){
            int delay=1+g/2,slot=(start+t+delay)%d,pos=slot*n+i;
            device float* ring=g%2?pi:pe;
            float next=ring[pos]+sum;
            valid=valid&&isfinite(sum)&&sum>=0.0f&&isfinite(next)&&next>=0.0f;
            ring[pos]=next;
        }
    }
    ok[i]=int(bool(ok[i])&&valid&&rank==end);
}
inline float clip_local(float x,float lo,float hi){return x<lo?lo:(x>hi?hi:x);}
kernel void update_edge(
    const device uchar* sp [[buffer(0)]],const device uchar* history [[buffer(1)]],
    device float* arrival [[buffer(2)]],const device float* post [[buffer(3)]],
    device float* weights [[buffer(4)]],device float* eligibility [[buffer(5)]],
    const device float* original [[buffer(6)]],const device int* source [[buffer(7)]],
    const device int* target [[buffer(8)]],const device int* delay [[buffer(9)]],
    const device uchar* inhibitory [[buffer(10)]],const device float* reward [[buffer(11)]],
    device int* valid [[buffer(12)]],constant int* shape [[buffer(13)]],
    constant float* c [[buffer(14)]],constant int* time_step [[buffer(15)]],
    constant int* modes [[buffer(16)]],uint tid [[thread_position_in_grid]]) {
    int n=shape[0],d=shape[1],start=shape[2],e=shape[5],t=time_step[0],j=int(tid);
    if(j>=e)return;
    int i=source[j],k=target[j],dl=delay[j],mode=modes[t];
    if(i<0||i>=n||k<0||k>=n||dl<1||dl>d||mode<0||mode>2){valid[j]=0;return;}
    int slot=(start+t+d-dl)%d;
    float event=float(history[slot*n+i]);
    float a=arrival[j]*c[5],p=post[k]*c[6];
    float delta=((c[8]*a)*float(sp[t*n+k]))-((c[9]*p)*event);
    float ar=a+event;arrival[j]=ar;
    bool ok=isfinite(delta)&&isfinite(ar)&&ar>=0.0f,inh=bool(inhibitory[j]);
    if(mode==0){
        float w=inh?weights[j]:clip_local(weights[j]+delta,c[11],c[12]);
        weights[j]=w;
        ok=ok&&isfinite(w)&&(inh?w==original[j]:(w>=c[11]&&w<=c[12]));
    }else{
        float el=inh?0.0f:(eligibility[j]*c[7])+delta;
        eligibility[j]=el;ok=ok&&isfinite(el)&&(!inh||el==0.0f);
        if(mode==2){
            float change=(c[10]*reward[t])*el;
            float w=inh?weights[j]:clip_local(weights[j]+change,c[11],c[12]);
            weights[j]=w;
            ok=ok&&isfinite(change)&&isfinite(w)&&(inh?w==original[j]:(w>=c[11]&&w<=c[12]));
        }
    }
    valid[j]=int(bool(valid[j])&&ok);
}

kernel void finish_post_history(
    const device uchar* sp [[buffer(0)]],device uchar* history [[buffer(1)]],
    device float* post [[buffer(2)]],device int* ok [[buffer(3)]],
    constant int* shape [[buffer(4)]],constant float* c [[buffer(5)]],
    uint tid [[thread_position_in_grid]]) {
    int n=shape[0],d=shape[1],start=shape[2],t=shape[3]-1,i=int(tid);
    if(i>=n)return;
    uchar emitted=sp[t*n+i];
    float p=(post[i]*c[6])+float(emitted);post[i]=p;
    history[((start+t)%d)*n+i]=emitted;
    ok[i]=int(bool(ok[i])&&isfinite(p)&&p>=0.0f);
}

kernel void apply_budget(
    device float* weights [[buffer(0)]],const device float* original [[buffer(1)]],
    const device uchar* inhibitory [[buffer(2)]],const device int* target [[buffer(3)]],
    const device int* ptr [[buffer(4)]],const device int* rows [[buffer(5)]],
    const device float* reward [[buffer(6)]],device int* valid [[buffer(7)]],
    constant int* shape [[buffer(8)]],constant float* c [[buffer(9)]],
    constant int* time_step [[buffer(10)]],uint tid [[thread_position_in_grid]]) {
    int n=shape[0],e=shape[5],t=time_step[0],i=int(tid);if(i>=n)return;
    int begin=ptr[i],end=ptr[i+1];
    if(begin<0||end<begin||end>e){valid[i]=0;return;}
    float total=0.0f;
    for(int j=begin;j<end;++j){
        int row=rows[j];if(row<0||row>=e||target[row]!=i){valid[i]=0;return;}
        total=total+(inhibitory[row]?0.0f:weights[row]);
    }
    bool ok=isfinite(total);
    float factor=(total>c[13]&&reward[t]!=0.0f)?c[13]/(total>0?total:1.0f):1.0f;
    float result=0.0f;
    for(int j=begin;j<end;++j){
        int row=rows[j];bool inh=bool(inhibitory[row]);float w=inh?weights[row]:weights[row]*factor;
        weights[row]=w;
        ok=ok&&isfinite(w)&&(inh?w==original[row]:(w>=c[11]&&w<=c[12]));
        result=result+(inh?0.0f:w);
    }
    valid[i]=int(bool(valid[i])&&ok&&isfinite(result)&&(result-c[13]<=c[14]));
}
"""


def packed_edge_source(source):
    """Only alter the learning edge index loads; budget and dynamics unchanged."""
    changes=(
        ("""const device float* original [[buffer(6)]],const device int* source [[buffer(7)]],
    const device int* target [[buffer(8)]],const device int* delay [[buffer(9)]],
    const device uchar* inhibitory [[buffer(10)]],const device float* reward [[buffer(11)]],
    device int* valid [[buffer(12)]],constant int* shape [[buffer(13)]],
    constant float* c [[buffer(14)]],constant int* time_step [[buffer(15)]],
    constant int* modes [[buffer(16)]]""",
         """const device float* original [[buffer(6)]],const device int* packed [[buffer(7)]],
    const device int* target [[buffer(8)]],const device float* reward [[buffer(9)]],
    device int* valid [[buffer(10)]],constant int* shape [[buffer(11)]],
    constant float* c [[buffer(12)]],constant int* time_step [[buffer(13)]],
    constant int* modes [[buffer(14)]]"""),
        ("int i=source[j],k=target[j],dl=delay[j],mode=modes[t];",
         """int word=packed[j];
    if(word<0){valid[j]=0;return;}
    int i=word&1048575,k=target[j],dl=((word>>20)&1023)+1,mode=modes[t];"""),
        ("bool ok=isfinite(delta)&&isfinite(ar)&&ar>=0.0f,inh=bool(inhibitory[j]);",
         "bool ok=isfinite(delta)&&isfinite(ar)&&ar>=0.0f,inh=bool((word>>30)&1);"),
    )
    for old,new in changes:
        if source.count(old)!=1:raise RuntimeError("Metal packed edge source anchor changed")
        source=source.replace(old,new)
    return source


def pack_metal_learning_edges(source,delay,inhibitory,n,d):
    """Checked private 31-bit source/delay/polarity encoding, canonical graph unchanged."""
    if type(n) is not int or type(d) is not int or not 1<=n<=2**20 or not 1<=d<=1024:
        raise ValueError("packed edge domain exceeds 31 bits")
    if (source.dtype not in (torch.int32,torch.int64) or delay.dtype not in (torch.int32,torch.int64)
            or inhibitory.dtype not in (torch.uint8,torch.bool) or source.ndim!=1
            or source.shape!=delay.shape or source.shape!=inhibitory.shape
            or source.device!=delay.device or source.device!=inhibitory.device):
        raise ValueError("packed edge metadata mismatch")
    src=source.cpu().long();dl=delay.cpu().long();inh=inhibitory.cpu().long()
    if not bool(((src>=0)&(src<n)&(dl>=1)&(dl<=d)&(inh>=0)&(inh<=1)).all()):
        raise ValueError("packed edge outside canonical bounds")
    word=src|((dl-1)<<20)|(inh<<30)
    if not bool(((word>=0)&(word<2**31)).all()):
        raise ValueError("packed edge exceeds nonnegative int32")
    if not (torch.equal(word&1048575,src) and torch.equal(((word>>20)&1023)+1,dl)
            and torch.equal((word>>30)&1,inh)):
        raise ValueError("packed edge roundtrip failed")
    return word.to(device=source.device,dtype=torch.int32).contiguous()


def single_pass_projection_source(source):
    """Load each packed incoming key once; keep every original group flush."""
    old="""    bool valid=true;
    for(int g=0;g<2*d;++g){
        float sum=0.0f;
        while(rank<end){
            int address=base+rank*32+lane,packed=key[address],group=packed>>20;
            if(packed<0||group<g||group>=2*d){ok[i]=0;return;}
            if(group>g)break;
            if(!present[g]){ok[i]=0;return;}
            int source=packed&1048575,row=rows[address];
            if(source<0||source>=n||row<0||row>=e){ok[i]=0;return;}
            if(sp[t*n+source])sum=sum+weights[row];
            ++rank;
        }
        if(present[g]){
            int delay=1+g/2,slot=(start+t+delay)%d,pos=slot*n+i;
            device float* ring=g%2?pi:pe;
            float next=ring[pos]+sum;
            valid=valid&&isfinite(sum)&&sum>=0.0f&&isfinite(next)&&next>=0.0f;
            ring[pos]=next;
        }
    }
    ok[i]=int(bool(ok[i])&&valid&&rank==end);"""
    new="""    bool valid=true;
    int g=0;
    float sum=0.0f;
    for(;rank<end;++rank){
        int address=base+rank*32+lane,packed=key[address],group=packed>>20;
        if(packed<0||group<g||group>=2*d){ok[i]=0;return;}
        // Finish the previous group and +0 for globally-present local gaps.
        while(g<group){
            if(present[g]){
                int delay=1+g/2,slot=(start+t+delay)%d,pos=slot*n+i;
                device float* ring=g%2?pi:pe;
                float next=ring[pos]+sum;
                valid=valid&&isfinite(sum)&&sum>=0.0f&&isfinite(next)&&next>=0.0f;
                ring[pos]=next;
            }
            ++g;sum=0.0f;
        }
        if(!present[group]){ok[i]=0;return;}
        int source=packed&1048575,row=rows[address];
        if(source<0||source>=n||row<0||row>=e){ok[i]=0;return;}
        if(sp[t*n+source])sum=sum+weights[row];
    }
    // Includes the empty-row case: preserve all globally-present +0 adds.
    for(;g<2*d;++g){
        if(present[g]){
            int delay=1+g/2,slot=(start+t+delay)%d,pos=slot*n+i;
            device float* ring=g%2?pi:pe;
            float next=ring[pos]+sum;
            valid=valid&&isfinite(sum)&&sum>=0.0f&&isfinite(next)&&next>=0.0f;
            ring[pos]=next;
        }
        sum=0.0f;
    }
    ok[i]=int(bool(ok[i])&&valid&&rank==end);"""
    if source.count(old)!=1:raise RuntimeError("Metal single-pass projection source anchor changed")
    return source.replace(old,new)



def post_factor_source(source):
    """Share the exact per-target depression coefficient, not the mutable trace."""
    anchors=(
        ("device uchar* history [[buffer(11)]],device float* post [[buffer(12)]],",
         "device uchar* history [[buffer(11)]],device float* post [[buffer(12)]],device float* post_factor [[buffer(13)]],"),
        ("    int slot=(start+t)%d,idx=slot*n+i;",
         "    post_factor[i]=c[9]*(post[i]*c[6]);\n    int slot=(start+t)%d,idx=slot*n+i;"),
        ("device float* arrival [[buffer(2)]],const device float* post [[buffer(3)]],",
         "device float* arrival [[buffer(2)]],const device float* post_factor [[buffer(3)]],"),
        ("float a=arrival[j]*c[5],p=post[k]*c[6];",
         "float a=arrival[j]*c[5];"),
        ("((c[9]*p)*event)", "(post_factor[k]*event)"),
    )
    for old,new in anchors:
        if source.count(old)!=1:raise RuntimeError("Metal post factor source anchor changed")
        source=source.replace(old,new)
    return source


def budget_identity_source(source):
    """Keep ordered reduction and checks; avoid a redundant identity rewrite."""
    anchors=(
        ("float total=0.0f;\n    for(int j=begin;j<end;++j){",
         "float total=0.0f;bool identity_ok=true;\n    for(int j=begin;j<end;++j){"),
        ("        total=total+(inhibitory[row]?0.0f:weights[row]);",
         """        bool inh=bool(inhibitory[row]);float w=weights[row];
        total=total+(inh?0.0f:w);
        identity_ok=identity_ok&&isfinite(w)&&(inh?w==original[row]:(w>=c[11]&&w<=c[12]));"""),
        ("    float result=0.0f;\n    for(int j=begin;j<end;++j){",
         """    if(factor==1.0f){
        // Multiplication by exactly +1 preserves all finite FP32 values,
        // including signed zero. The ordered result is the same total.
        valid[i]=int(bool(valid[i])&&ok&&identity_ok&&(total-c[13]<=c[14]));
        return;
    }
    // Validate scaled weights below. Identity-only validity does not apply.
    float result=0.0f;
    for(int j=begin;j<end;++j){"""),
    )
    for old,new in anchors:
        if source.count(old)!=1:raise RuntimeError("Metal budget identity source anchor changed")
        source=source.replace(old,new)
    return source


def shared_ring_slot_source(source):
    """Use the trusted per-step slot table, valid for non-power-of-two rings."""
    anchors=(
        ("int i=int(tid), t=time_step[0]; if(i>=n)return;",
         """int i=int(tid), t=time_step[0],now=time_step[1]; if(i>=n)return;
    if(now<0||now>=d){ok[i]=0;return;}"""),
        ("history[((start+t-1)%d)*n+i]=previous;",
         "history[(now>0?now-1:d-1)*n+i]=previous;"),
        ("int slot=(start+t)%d,idx=slot*n+i;",
         "int slot=now,idx=slot*n+i;"),
        ("int t=time_step[0],i=int(tid);if(i>=n)return;",
         """int t=time_step[0],i=int(tid),now=time_step[1];if(i>=n)return;
    if(now<0||now>=d){ok[i]=0;return;}"""),
        ("int slot=(start+t+d-dl)%d;",
         """int now=time_step[1];
    if(now<0||now>=d){valid[j]=0;return;}
    int raw=now+d-dl,slot=raw>=d?raw-d:raw;"""),
    )
    for old,new in anchors:
        if source.count(old)!=1:raise RuntimeError("Metal ring slot source anchor changed")
        source=source.replace(old,new)
    old="int delay=1+g/2,slot=(start+t+delay)%d,pos=slot*n+i;"
    expected=2 if "while(g<group)" in source else 1
    if source.count(old)!=expected:raise RuntimeError("Metal ring slot projection anchor changed")
    return source.replace(old,"int delay=1+g/2,raw=now+delay,slot=raw>=d?raw-d:raw,pos=slot*n+i;")


def ring_step_table(start,steps,rings,device):
    """Host-constructed contiguous (logical chunk index, cyclic slot) table."""
    if not 1<=steps<=1000000 or not 1<=rings<=1024 or start<0:
        raise ValueError("invalid ring step table domain")
    first=start%rings
    t=torch.arange(steps,dtype=torch.int32,device="cpu")
    return torch.stack((t,(t+first).remainder(rings)),dim=1).to(device).contiguous()


def shared_arrival_source(source):
    """Update same-source/delay arrival groups once, inside source integration."""
    # Transform last, after independent source variants have been applied.
    post_factor="device float* post_factor [[buffer(13)]]" in source
    integrate_anchor=("device float* post_factor [[buffer(13)]]," if post_factor
                      else "device float* post [[buffer(12)]],")
    first=14 if post_factor else 13
    if source.count(integrate_anchor)!=1:raise RuntimeError("shared arrival integrate anchor changed")
    source=source.replace(integrate_anchor,integrate_anchor+
        f"device float* arrival_groups [[buffer({first})]],device float* decayed_groups [[buffer({first+1})]],")
    slot_anchor=("    int slot=now,idx=slot*n+i;" if "int slot=now,idx=slot*n+i;" in source
                 else "    int slot=(start+t)%d,idx=slot*n+i;")
    loop="""    // This source thread owns the previous-history write and every
    // delay group for that source. All edge readers run after integrate.
    for(int dl=1;dl<=d;++dl){
        int group=(dl-1)*n+i,read_slot=(start+t+d-dl)%d;
        float event=float(history[read_slot*n+i]);
        float a=arrival_groups[group]*c[5];
        decayed_groups[group]=a;
        arrival_groups[group]=a+event;
    }
"""
    if source.count(slot_anchor)!=1:raise RuntimeError("shared arrival history anchor changed")
    source=source.replace(slot_anchor,loop+slot_anchor)
    mode_anchor=("constant int* modes [[buffer(14)]]," if "constant int* modes [[buffer(14)]]" in source
                 else "constant int* modes [[buffer(16)]],")
    idx=15 if "buffer(14)" in mode_anchor else 17
    if source.count(mode_anchor)!=1:raise RuntimeError("shared arrival edge signature changed")
    source=source.replace(mode_anchor,mode_anchor+f"const device float* decayed_groups [[buffer({idx})]],")
    anchors=(("device float* arrival [[buffer(2)]]","const device float* arrival [[buffer(2)]]"),
             ("float a=arrival[j]*c[5]","int group=(dl-1)*n+i;float a=decayed_groups[group]"),
             ("float ar=a+event;arrival[j]=ar;","float ar=arrival[group];"))
    for old,new in anchors:
        if source.count(old)!=1:raise RuntimeError("shared arrival edge anchor changed")
        source=source.replace(old,new)
    return source


def fused_emit_learning_source(source):
    """Single target owns each row; deliver old weight before learning it."""
    # Only used with the verified target-major, packed, single-pass setup.
    if "while(g<group)" not in source or "const device int* packed [[buffer(7)]]" not in source or "float a=arrival[j]*c[5];" not in source:
        raise RuntimeError("fused emission requires packed single-pass shared post source")
    if "now=time_step[1]" in source or "arrival_groups[group]" in source:
        raise RuntimeError("fused emission does not support shared ring/arrival source")
    clip="inline float clip_local(float x,float lo,float hi){return x<lo?lo:(x>hi?hi:x);}"
    if source.count(clip)!=1:raise RuntimeError("fused emission clip anchor changed")
    start=source.index("kernel void update_edge(")
    end=source.index("kernel void finish_post_history(")
    helper=source[start:end].replace("kernel void update_edge(","inline void learn_edge(",1)
    helper=re.sub(r"\[\[(?:buffer\(\d+\)|thread_position_in_grid)\]\]","",helper)
    source=source.replace(clip,"",1)
    source=source.replace("kernel void emit_project(",clip+"\n"+helper+"kernel void emit_project(",1)
    old="const device uchar* sp [[buffer(0)]],const device float* weights [[buffer(1)]],"
    new="const device uchar* sp [[buffer(0)]],device float* weights [[buffer(1)]],"
    sig="constant int* time_step [[buffer(11)]],uint tid [[thread_position_in_grid]])"
    extra="""constant int* time_step [[buffer(11)]],
    const device uchar* history [[buffer(12)]],device float* arrival [[buffer(13)]],
    const device float* post [[buffer(14)]],device float* eligibility [[buffer(15)]],
    const device float* original [[buffer(16)]],const device int* packed_edges [[buffer(17)]],
    const device int* targets [[buffer(18)]],const device float* reward [[buffer(19)]],
    device int* edge_valid [[buffer(20)]],constant float* c [[buffer(21)]],
    constant int* modes [[buffer(22)]],uint tid [[thread_position_in_grid]])"""
    delivery="if(sp[t*n+source])sum=sum+weights[row];"
    learned="""if(sp[t*n+source])sum=sum+weights[row];
        // This projection owns this row exactly once. Its old weight
        // contributes to the sum before the local learning write.
        learn_edge(sp,history,arrival,post,weights,eligibility,original,packed_edges,
            targets,reward,edge_valid,shape,c,time_step,modes,uint(row));"""
    for before,after in ((old,new),(sig,extra),(delivery,learned)):
        if source.count(before)!=1:raise RuntimeError("fused emission source anchor changed")
        source=source.replace(before,after)
    return source


def aggregate_edge_validity_source(source):
    """All original predicates; atomically latch any invalid edge for the chunk."""
    start=source.index("kernel void update_edge(")
    end=source.index("kernel void finish_post_history(")
    edge=source[start:end]
    sig=re.findall(r"device int\* valid \[\[buffer\(\d+\)\]\]",edge)
    if len(sig)!=1:raise RuntimeError("aggregate edge validity pointer anchor changed")
    candidate=edge.replace(sig[0],sig[0].replace("device int*","device atomic_int*"))
    early="valid[j]=0;return;"
    if candidate.count(early) not in (1,2,3):raise RuntimeError("aggregate edge early rejection anchor changed")
    candidate=candidate.replace(early,"atomic_store_explicit(valid,0,memory_order_relaxed);return;")
    tail="valid[j]=int(bool(valid[j])&&ok);"
    if candidate.count(tail)!=1:raise RuntimeError("aggregate edge validity tail anchor changed")
    candidate=candidate.replace(tail,"if(!ok)atomic_store_explicit(valid,0,memory_order_relaxed);")
    if "valid[j]" in candidate:raise RuntimeError("aggregate edge validity residual per-edge flag")
    return source[:start]+candidate+source[end:]


def pack_target_block_edges(source,target,delay,inhibitory,n,d):
    """Stable target-major block base plus exact nonnegative 31-bit word."""
    if type(n) is not int or type(d) is not int or not 1<=n<=2**20 or not 1<=d<=1024:
        raise ValueError("target block domain exceeds native bounds")
    sb=max(1,(n-1).bit_length());db=max(1,(d-1).bit_length())
    shift=sb+db+1
    if shift>=31:raise ValueError("target block offset has no available bits")
    if (source.ndim!=1 or source.dtype not in (torch.int32,torch.int64)
            or target.dtype not in (torch.int32,torch.int64) or delay.dtype not in (torch.int32,torch.int64)
            or inhibitory.dtype not in (torch.bool,torch.uint8)
            or any(t.shape!=source.shape or t.device!=source.device for t in (target,delay,inhibitory))):
        raise ValueError("target block metadata mismatch")
    src=source.cpu().long();dst=target.cpu().long();dl=delay.cpu().long();inh=inhibitory.cpu().long()
    if not bool(((src>=0)&(src<n)&(dst>=0)&(dst<n)&(dl>=1)&(dl<=d)&(inh>=0)&(inh<=1)).all()):
        raise ValueError("target block endpoint out of bounds")
    if not bool((dst[1:]>=dst[:-1]).all()):raise ValueError("target block requires stable target-major order")
    base=dst[::256].contiguous();expanded=base.repeat_interleave(256)[:dst.numel()]
    off=dst-expanded
    if not bool(((off>=0)&(off<(1<<(31-shift)))).all()):
        raise ValueError("target block offset exceeds available bits")
    word=src|((dl-1)<<sb)|(inh<<(sb+db))|(off<<shift)
    if not bool(((word>=0)&(word<2**31)).all()):raise ValueError("target block word exceeds 31 bits")
    if not (torch.equal(word&((1<<sb)-1),src) and torch.equal(((word>>sb)&((1<<db)-1))+1,dl)
            and torch.equal((word>>(sb+db))&1,inh) and torch.equal(expanded+(word>>shift),dst)):
        raise ValueError("target block roundtrip failed")
    return word.to(source.device,dtype=torch.int32).contiguous(),base.to(source.device,dtype=torch.int32).contiguous(),(sb,db)


def target_block_edge_source(source,bits):
    """Compile-time decode, one shared base per 256 contiguous edges."""
    sb,db=bits
    if not (type(sb) is int and type(db) is int and 1<=sb<=20 and 1<=db<=10 and sb+db+1<31):
        raise ValueError("invalid target block bit allocation")
    shift=sb+db+1
    old="int i=word&1048575,k=target[j],dl=((word>>20)&1023)+1,mode=modes[t];"
    new=f"""int base=target_base[j/256];
    if(base<0||base>=n){{valid[j]=0;return;}}
    int i=word&{(1<<sb)-1},k=base+(word>>{shift}),dl=((word>>{sb})&{(1<<db)-1})+1,mode=modes[t];"""
    anchors=(("const device int* target [[buffer(8)]],","const device int* target_base [[buffer(8)]],"),
             (old,new),("inh=bool((word>>30)&1);",f"inh=bool((word>>{sb+db})&1);"))
    for a,b in anchors:
        if source.count(a)!=1:raise RuntimeError("target block source anchor changed")
        source=source.replace(a,b)
    return source

def pack_projection_word(ptr,degree,key,rows,bptr,n,d,e):
    """Pack exact source/group and target-local edge row into one signed word.

    The stable target-major budget pointer defines each target's contiguous
    weight range. Padding is never read; verify every live slot and row.
    """
    if not 1<=n<=2**20 or not 1<=d<=1024 or not 0<=e<2**31:
        raise ValueError("projection word domain")
    if any(t.ndim!=1 or t.dtype!=torch.int32 or t.device!=key.device for t in (ptr,degree,key,rows,bptr)):
        raise ValueError("projection word metadata")
    q,deg,k,r,b=(t.cpu().long() for t in (ptr,degree,key,rows,bptr))
    if q.numel()!=(n+31)//32+1 or deg.numel()!=n or b.numel()!=n+1 or k.shape!=r.shape:
        raise ValueError("projection word shapes")
    if not (int(q[0])==int(b[0])==0 and int(b[-1])==e and int(q[-1])==(k.numel() if e else 0) and (e or k.numel()==1)
            and bool((deg>=0).all()) and torch.equal(b[1:]-b[:-1],deg)
            and bool((q[1:]>=q[:-1]).all()) and bool(((q[1:]-q[:-1])%32==0).all())):
        raise ValueError("projection word pointer mismatch")
    sb=max(1,(n-1).bit_length());gb=max(1,(2*d-1).bit_length());shift=sb+gb
    rb=max(1,(max(0,int(deg.max())-1)).bit_length())
    if shift+rb>31:raise ValueError("projection word bit domain")
    word=torch.zeros_like(k)
    if e:
        target=torch.repeat_interleave(torch.arange(n),deg)
        rank=torch.arange(e)-b[target]
        addr=q[target//32]+rank*32+target%32
        if not bool(((addr>=q[target//32])&(addr<q[target//32+1])&(addr>=0)&(addr<k.numel())).all()):
            raise ValueError("projection word address mismatch")
        live=k[addr];row=r[addr]
        src=live&1048575;grp=live>>20;off=row-b[target]
        if not (bool(((live>=0)&(src<n)&(grp>=0)&(grp<2*d)&(off>=0)&(off<deg[target])).all())
                and torch.equal(row.sort().values,torch.arange(e)) and int((r>=0).sum())==e):
            raise ValueError("projection word row mismatch")
        value=src|(grp<<sb)|(off<<shift)
        if not bool(((value>=0)&(value<2**31)).all()):raise ValueError("projection word overflow")
        if not (torch.equal(value&((1<<sb)-1),src) and torch.equal((value>>sb)&((1<<gb)-1),grp)
                and torch.equal(b[target]+(value>>shift),row)):
            raise ValueError("projection word roundtrip failed")
        word[addr]=value
    elif bool((r>=0).any()):raise ValueError("projection word unexpected empty row")
    return word.to(key.device,dtype=torch.int32).contiguous(),(sb,gb)


def projection_word_source(source,bits):
    sb,gb=bits
    if not (type(sb) is int and type(gb) is int and 1<=sb<=20 and 1<=gb<=11 and sb+gb<31):
        raise ValueError("invalid projection word bits")
    start=source.index("kernel void emit_project(");end=source.index("inline float clip_local",start)
    s=source[start:end]
    changes=(
        ("const device int* rows [[buffer(5)]]","const device int* target_ptr [[buffer(5)]]"),
        ("    bool valid=true;","    int row_base=target_ptr[i],row_end=target_ptr[i+1];\n    if(row_base<0||row_end<row_base||row_end>e||row_end-row_base!=end){ok[i]=0;return;}\n    bool valid=true;"),
        ("group=packed>>20",f"group=(packed>>{sb})&{(1<<gb)-1}"),
        ("int source=packed&1048575,row=rows[address];",f"int source=packed&{(1<<sb)-1},offset=packed>>{sb+gb};\n        if(offset<0||offset>=row_end-row_base){{ok[i]=0;return;}}\n        int row=row_base+offset;"),
    )
    for a,b in changes:
        if s.count(a)!=1:raise RuntimeError("projection word source anchor changed")
        s=s.replace(a,b)
    return source[:start]+s+source[end:]


def pack_projection_group_ends(ptr,degree,key,target_ptr,present,n,d,e,bits):
    """Two guarded int32 words per target encode eight cumulative uint8 ends.
    
    Reuse the validated packed projection word, require sorted live groups,
    and prove the decoded intervals partition every original target row.
    """
    sb,gb=bits
    if (type(n) is not int or not 1<=n<=2**20 or d!=4 or gb!=3 or
            sb!=max(1,(n-1).bit_length()) or type(e) is not int or not 0<=e<2**31):
        raise ValueError("group-parallel projection requires checked four-delay domain")
    if any(x.dtype!=torch.int32 or x.ndim!=1 or x.device!=key.device or not x.is_contiguous()
           for x in (ptr,degree,key,target_ptr)) or present.dtype!=torch.uint8 or present.device!=key.device or present.shape!=(8,):
        raise ValueError("group-parallel layout metadata mismatch")
    q,deg,k,b,pr=(x.cpu().long() for x in (ptr,degree,key,target_ptr,present))
    if (q.shape!=((n+31)//32+1,) or deg.shape!=(n,) or b.shape!=(n+1,)
            or int(q[0])!=0 or int(q[-1])!=(k.numel() if e else 0)
            or int(b[0])!=0 or int(b[-1])!=e
            or not bool(((deg>=0)&(deg<=255)).all())
            or not torch.equal(b[1:]-b[:-1],deg)
            or not bool(((q[1:]-q[:-1])>=0).all())
            or not bool(((q[1:]-q[:-1])%32==0).all())
            or not bool(((pr==0)|(pr==1)).all())):
        raise ValueError("group-parallel pointer/degree/flag bounds")
    if e:
        target=torch.repeat_interleave(torch.arange(n,dtype=torch.long),deg)
        rank=torch.arange(e,dtype=torch.long)-b[target]
        address=q[target//32]+rank*32+target%32
        if not bool(((address>=q[target//32])&(address<q[target//32+1])&(address<k.numel())).all()):
            raise ValueError("group-parallel live slot bounds")
        live=k[address]
        grp=(live>>sb)&7
        offset=live>>(sb+gb)
        src=live&((1<<sb)-1)
        if (not bool(((live>=0)&(src<n)&(offset>=0)&(offset<deg[target])).all())
                or not bool((pr[grp]==1).all())
                or not torch.equal((b[target]+offset).sort().values,torch.arange(e))
                or not bool(((target[1:]>target[:-1])|(grp[1:]>=grp[:-1])).all())):
            raise ValueError("group-parallel live group/order/row mismatch")
        counts=torch.bincount(target*8+grp,minlength=n*8).reshape(n,8)
    else:
        counts=torch.zeros((n,8),dtype=torch.long)
    ends=counts.cumsum(dim=1)
    if not torch.equal(ends[:,-1],deg):raise ValueError("group-parallel partition mismatch")
    words=torch.stack(tuple(sum(ends[:,4*w+g]<<(8*g) for g in range(4)) for w in range(2))).to(torch.int32).contiguous()
    decoded=torch.stack(tuple((words[g//4].long()>>(8*(g%4)))&255 for g in range(8)),dim=1)
    if not torch.equal(decoded,ends):raise ValueError("group-parallel end roundtrip failed")
    return words.to(key.device).contiguous()


def group_parallel_projection_source(source,bits):
    """One thread per target x group; unique ring cell and failure-only validity."""
    sb,gb=bits
    if type(sb) is not int or not 1<=sb<=20 or gb!=3:
        raise ValueError("group-parallel projection bit domain")
    start=source.index("kernel void emit_project(")
    end=source.index("inline float clip_local",start)
    old=source[start:end]
    if "const device int* target_ptr [[buffer(5)]]" not in old or "offset=packed>>" not in old:
        raise ValueError("group-parallel projection requires checked packed word")
    shader=r"""
kernel void emit_project(
    const device uchar* sp [[buffer(0)]],const device float* weights [[buffer(1)]],
    const device int* ptr [[buffer(2)]],const device int* degree [[buffer(3)]],
    const device int* key [[buffer(4)]],const device int* target_ptr [[buffer(5)]],
    const device uchar* present [[buffer(6)]],
    device float* pe [[buffer(7)]],device float* pi [[buffer(8)]],
    device atomic_int* ok [[buffer(9)]],constant int* shape [[buffer(10)]],
    constant int* time_step [[buffer(11)]],const device int* ends [[buffer(12)]],
    uint tid [[thread_position_in_grid]]) {
    int n=shape[0],d=shape[1],start=shape[2],e=shape[5],slots=shape[6];
    int t=time_step[0],i=int(tid)%n,g=int(tid)/n;
    if(g>=8)return;
    if(d!=4){atomic_store_explicit(ok+i,0,memory_order_relaxed);return;}
    int block=i/32,lane=i%32,base=ptr[block],bound=ptr[block+1],end=degree[i];
    if(base<0||bound<base||bound>slots||(bound-base)%32!=0||end<0||end>255||end>(bound-base)/32){
        atomic_store_explicit(ok+i,0,memory_order_relaxed);return;
    }
    int row_base=target_ptr[i],row_end=target_ptr[i+1];
    if(row_base<0||row_end<row_base||row_end>e||row_end-row_base!=end){
        atomic_store_explicit(ok+i,0,memory_order_relaxed);return;
    }
    uint word=as_type<uint>(ends[(g/4)*n+i]);
    int hi=int((word>>(8*(g%4)))&255u),lo=0;
    if(g>0){
        uint prev=as_type<uint>(ends[((g-1)/4)*n+i]);
        lo=int((prev>>(8*((g-1)%4)))&255u);
    }
    if(lo>hi||hi>end||(g==7&&hi!=end)||(!present[g]&&lo!=hi)){
        atomic_store_explicit(ok+i,0,memory_order_relaxed);return;
    }
    if(!present[g])return;
    float sum=0.0f;
    for(int rank=lo;rank<hi;++rank){
        int address=base+rank*32+lane,packed=key[address];
        int group=(packed>>SOURCE_BITS)&7,source=packed&SOURCE_MASK,offset=packed>>OFFSET_SHIFT;
        if(packed<0||group!=g||source<0||source>=n||offset<0||offset>=end){
            atomic_store_explicit(ok+i,0,memory_order_relaxed);return;
        }
        if(sp[t*n+source])sum=sum+weights[row_base+offset];
    }
    int delay=1+g/2,slot=(start+t+delay)%d,pos=slot*n+i;
    device float* ring=g%2?pi:pe;
    float next=ring[pos]+sum;
    if(!isfinite(sum)||sum<0.0f||!isfinite(next)||next<0.0f)
        atomic_store_explicit(ok+i,0,memory_order_relaxed);
    ring[pos]=next;
}
"""
    shader=(shader.replace("SOURCE_BITS",str(sb)).replace("SOURCE_MASK",str((1<<sb)-1))
            .replace("OFFSET_SHIFT",str(sb+gb)))
    return source[:start]+shader.lstrip("\n")+source[end:]


def power_two_ring_size(size):
    return type(size) is int and 1<=size<=1024 and size&(size-1)==0


def ring_mask_source(source,size):
    """Exact nonnegative integer ring indexing for a fixed power-of-two depth.

    Host verifies the real ring depth before dispatch. All operands are bounded
    nonnegative: previous index only for t>0, delay<=d, start reduced modulo d.
    Each expression preserves the original logical step and delay order.
    """
    if not power_two_ring_size(size):raise ValueError("ring mask requires power-of-two depth")
    mask=size-1
    for expr,counts in (("start+t-1",(1,)),("start+t",(2,)),
                        ("start+t+delay",(1,2)),("start+t+d-dl",(1,))):
        old=f"({expr})%d"
        if source.count(old) not in counts:raise RuntimeError("ring mask source anchor changed")
        source=source.replace(old,f"(({expr})&{mask})")
    if "%d" in source:raise RuntimeError("ring mask residual modulo")
    return source


def paired_trace_source(source):
    """One float2 load/store for FP32 arrival and eligibility in reward mode."""
    start=source.index("kernel void update_edge(");end=source.index("kernel void finish_post_history(")
    x=source[start:end]
    changes=(
        ("device float* arrival [[buffer(2)]]","device float2* arrival [[buffer(2)]]"),
        ("mode<0||mode>2","mode<1||mode>2"),
        ("float a=arrival[j]*c[5];","float2 prior=arrival[j];float a=prior.x*c[5];"),
        ("float ar=a+event;arrival[j]=ar;","float ar=a+event;"),
        ("float el=inh?0.0f:(eligibility[j]*c[7])+delta;","float el=inh?0.0f:(prior.y*c[7])+delta;"),
        ("eligibility[j]=el;ok=","arrival[j]=float2(ar,el);ok="),
    )
    for a,b in changes:
        if x.count(a)!=1:raise RuntimeError("paired trace source anchor changed")
        x=x.replace(a,b)
    if "eligibility[j]" in x:raise RuntimeError("paired trace residual scalar access")
    return source[:start]+x+source[end:]


def conditional_arrival_store_source(source):
    """Skip a scalar arrival store only if the computed FP32 bits are identical.

    Keep the original arithmetic, all reads needed by delta, and every
    validity predicate. Bit comparison (not float ==) preserves signed zero.
    """
    start=source.index("kernel void update_edge(")
    end=source.index("kernel void finish_post_history(",start)
    edge=source[start:end]
    anchors=(
        ("float a=arrival[j]*c[5];","float prior_arrival=arrival[j];float a=prior_arrival*c[5];"),
        ("float ar=a+event;arrival[j]=ar;",
         "float ar=a+event;if(as_type<uint>(prior_arrival)!=as_type<uint>(ar))arrival[j]=ar;"),
    )
    if "device float* arrival" not in edge or "atomic_store_explicit" not in edge:
        raise ValueError("conditional arrival requires separate scalar aggregate edge shader")
    for old,new in anchors:
        if edge.count(old)!=1:raise RuntimeError("conditional arrival store anchor changed")
        edge=edge.replace(old,new)
    return source[:start]+edge+source[end:]


def vector_output_source(source):
    """Store the four original FP32 outputs as one float4 per neuron-step."""
    start=source.index("kernel void integrate_step(")
    end=source.index("kernel void emit_project(",start)
    integrate=source[start:end]
    anchors=(
        ("device float* trace [[buffer(6)]]","device float4* trace [[buffer(6)]]"),
        ("int out=t*n+i,stride=steps*n;","int out=t*n+i;"),
        ("trace[out]=v;trace[stride+out]=w;trace[2*stride+out]=ec;trace[3*stride+out]=ic;",
         "trace[out]=float4(v,w,ec,ic);"),
    )
    for old,new in anchors:
        if integrate.count(old)!=1:raise RuntimeError("Metal vector output anchor changed")
        integrate=integrate.replace(old,new)
    return source[:start]+integrate+source[end:]


def compress_neuron_parameter_table(table):
    """Checked exact FP32 bit dictionary across ten intrinsic fields."""
    if table.ndim!=2 or table.shape[0]!=10 or table.dtype!=torch.float32 or not table.is_contiguous():
        raise ValueError("neuron table must be contiguous ten-field FP32")
    n=table.shape[1]
    if not 1<=n<=2**20:raise ValueError("parameter table neuron count")
    cpu=table.detach().cpu().contiguous()
    if not bool(torch.isfinite(cpu).all()):raise ValueError("nonfinite intrinsic parameters")
    rows=cpu.view(torch.int32).t().contiguous()
    unique,inv=torch.unique(rows,dim=0,return_inverse=True)
    count=unique.shape[0]
    if not 1<=count<=4096 or count*40+n*4>=40*n:
        raise ValueError("intrinsic parameter dictionary does not reduce bytes")
    if not bool(((inv>=0)&(inv<count)).all()) or not torch.equal(unique.index_select(0,inv),rows):
        raise ValueError("intrinsic parameter exact reconstruction failed")
    compact=unique.t().contiguous().view(torch.float32)
    return compact.to(table.device).contiguous(),inv.to(table.device,dtype=torch.int32).contiguous()


def compact_neuron_parameter_source(source,count):
    """Compile-time exact table stride; no change to the arithmetic."""
    if type(count) is not int or not 1<=count<=4096:
        raise ValueError("invalid intrinsic dictionary stride")
    start=source.index("kernel void integrate_step(")
    end=source.index("kernel void emit_project(",start)
    x=source[start:end]
    old="uint tid [[thread_position_in_grid]]) {"
    if x.count(old)!=1:raise RuntimeError("intrinsic table source anchor changed")
    # Buffer positions after the shared post-factor argument; unsupported
    # alternate profiles are refused by constructor before compilation.
    x=x.replace(old,"const device int* parameter_ids [[buffer(14)]],\n    "+old)
    anchor="int i=int(tid), t=time_step[0]; if(i>=n)return;"
    if x.count(anchor)!=1:raise RuntimeError("intrinsic index source anchor changed")
    x=x.replace(anchor,anchor+f"\n    int pidx=parameter_ids[i];if(pidx<0||pidx>={count}){{ok[i]=0;return;}}")
    for k in range(10):
        old="params["+("i" if k==0 else "n+i" if k==1 else f"{k}*n+i")+"]"
        new="params["+("pidx" if k==0 else f"{k*count}+pidx")+"]"
        if x.count(old)!=1:raise RuntimeError("intrinsic field source anchor changed")
        x=x.replace(old,new)
    return source[:start]+x+source[end:]


def conditional_projection_store_source(source):
    """Preserve both ordered group flushes, skip only bit-identical ring stores."""
    start=source.index("kernel void emit_project(")
    end=source.index("inline float clip_local",start)
    x=source[start:end]
    # No skipping a global-present group, validity check, float operation,
    # or -0 to +0 transition. The same single thread owns this ring cell.
    old="float next=ring[pos]+sum;"
    new="float before=ring[pos];float next=before+sum;"
    write="ring[pos]=next;"
    guarded="if(as_type<uint>(before)!=as_type<uint>(next))ring[pos]=next;"
    if x.count(old)!=2 or x.count(write)!=2:
        raise RuntimeError("conditional projection store source anchors changed")
    return source[:start]+x.replace(old,new).replace(write,guarded)+source[end:]


def checked_edge_group_size(value):
    if type(value) is not int or value not in (256,512):
        raise ValueError("native edge group size must be 256 or 512")
    return value


@lru_cache(maxsize=64)
def build_metal_learning(packed_edge_indices=False,single_pass_projection=False,shared_post_factor=False,budget_identity=False,shared_ring_slot=False,shared_arrival=False,fused_emit_learning=False,aggregate_edge_validity=False,target_block_bits=None,projection_word_bits=None,ring_mask_size=None,paired_trace=False,conditional_arrival_store=False,vector_output=False,group_parallel_projection=False,compact_neuron_count=None,conditional_projection_store=False,register_bin_projection=False):
    if not hasattr(torch.mps,"compile_shader"):
        raise RuntimeError("Metal shader API unavailable")
    source=packed_edge_source(METAL_SOURCE) if packed_edge_indices else METAL_SOURCE
    if single_pass_projection:source=single_pass_projection_source(source)
    if shared_post_factor:source=post_factor_source(source)
    if budget_identity:source=budget_identity_source(source)
    if shared_ring_slot:source=shared_ring_slot_source(source)
    if shared_arrival:source=shared_arrival_source(source)
    if fused_emit_learning:source=fused_emit_learning_source(source)
    if target_block_bits is not None:
        if not packed_edge_indices or shared_arrival or shared_ring_slot or fused_emit_learning:
            raise ValueError("target block source requires packed separate edge")
        source=target_block_edge_source(source,target_block_bits)
    if projection_word_bits is not None:
        if not single_pass_projection or fused_emit_learning or shared_ring_slot:raise ValueError("projection word requires separate single-pass projection")
        source=projection_word_source(source,projection_word_bits)
    if paired_trace:
        if not shared_post_factor or shared_arrival or fused_emit_learning:raise ValueError("paired trace requires separate shared-post edge kernel")
        source=paired_trace_source(source)
    if aggregate_edge_validity:
        if fused_emit_learning:raise ValueError("aggregate edge validity requires separate edge dispatch")
        source=aggregate_edge_validity_source(source)
    if ring_mask_size is not None:
        if shared_ring_slot or shared_arrival or fused_emit_learning:raise ValueError("ring mask requires separate nonshared ring kernels")
        source=ring_mask_source(source,ring_mask_size)
    if type(conditional_arrival_store) is not bool:raise TypeError("conditional_arrival_store must be boolean")
    if conditional_arrival_store:
        if not (shared_post_factor and aggregate_edge_validity and target_block_bits is not None
                and projection_word_bits is not None and not shared_arrival and not fused_emit_learning and not paired_trace
                and not shared_ring_slot and ring_mask_size is None):
            raise ValueError("conditional arrival requires packed scalar separate edge shader")
        source=conditional_arrival_store_source(source)
    if type(vector_output) is not bool:raise TypeError("vector_output must be boolean")
    if vector_output:
        if not (target_block_bits is not None and projection_word_bits is not None
                and not shared_arrival and not fused_emit_learning and not paired_trace
                and not shared_ring_slot and ring_mask_size is None and not conditional_arrival_store):
            raise ValueError("vector output requires separate packed scalar learning")
        source=vector_output_source(source)
    if type(group_parallel_projection) is not bool:raise TypeError("group_parallel_projection must be boolean")
    if group_parallel_projection:
        if not (projection_word_bits is not None and target_block_bits is not None and not shared_ring_slot
                and not fused_emit_learning and not paired_trace and not shared_arrival and not conditional_arrival_store
                and not vector_output and ring_mask_size is None):
            raise ValueError("group-parallel projection requires separate packed scalar profile")
        source=group_parallel_projection_source(source,projection_word_bits)
    if compact_neuron_count is not None:
        if not (shared_post_factor and projection_word_bits is not None and target_block_bits is not None
                and not shared_arrival and not shared_ring_slot and not fused_emit_learning and not paired_trace
                and not vector_output and not conditional_arrival_store and not group_parallel_projection and ring_mask_size is None):
            raise ValueError("intrinsic dictionary requires separate packed scalar profile")
        source=compact_neuron_parameter_source(source,compact_neuron_count)
    if type(conditional_projection_store) is not bool:raise TypeError("conditional_projection_store must be boolean")
    if conditional_projection_store:
        if compact_neuron_count is None:
            raise ValueError("conditional projection store requires exact intrinsic dictionary")
        source=conditional_projection_store_source(source)
    if type(register_bin_projection) is not bool:raise TypeError("register_bin_projection must be boolean")
    if register_bin_projection:
        if compact_neuron_count is None or conditional_projection_store:
            raise ValueError("register bins require unconditional exact intrinsic dictionary")
        from evaluation.metal_register_bin_projection import register_bin_projection_source
        source=register_bin_projection_source(source,projection_word_bits)
    return torch.mps.compile_shader(source)




def target_major_permutation(target,n):
    """Stable private layout and inverse; canonical edge order is not changed."""
    if target.ndim!=1 or target.dtype not in (torch.int32,torch.int64) or not 1<=n<=1048576:
        raise ValueError("invalid target-major endpoint domain")
    t=target.cpu().long()
    e=t.numel()
    if e>=2**31 or not bool(((t>=0)&(t<n)).all()):
        raise ValueError("target-major endpoint out of bounds")
    order=torch.argsort(t,stable=True)
    index=torch.arange(e,dtype=torch.long)
    inverse=torch.empty_like(order)
    inverse.index_copy_(0,order,index)
    if not torch.equal(order[inverse],index) or not torch.equal(inverse[order],index):
        raise ValueError("target-major permutation not bijective")
    sorted_target=t[order]
    if not bool((sorted_target[1:]>=sorted_target[:-1]).all()):
        raise ValueError("target-major target order changed")
    same=sorted_target[1:]==sorted_target[:-1]
    if not bool((order[1:][same]>order[:-1][same]).all()):
        raise ValueError("target-major stable order changed")
    return order,inverse


def remap_edge_rows(rows,order,inverse):
    """Remap only row IDs; preserve every traversal position and -1 pad."""
    if rows.dtype!=torch.int32 or rows.ndim!=1:
        raise ValueError("invalid target-major rows")
    r=rows.cpu().clone()
    e=order.numel()
    if not bool(((r>=-1)&(r<e)).all()):
        raise ValueError("target-major row out of bounds")
    use=r>=0
    old=r[use].long()
    if old.numel()!=e or not torch.equal(torch.sort(old).values,torch.arange(e,dtype=torch.long)):
        raise ValueError("target-major row map not bijective")
    new=inverse[old]
    if not torch.equal(order[new],old):
        raise ValueError("target-major row remap failed")
    r[use]=new.to(torch.int32)
    return r.to(rows.device).contiguous()


def dense_arrival_layout(source,delay,n,d):
    """Private native-edge-order group IDs, representatives and presence."""
    if not 1<=n<=1048576 or not 1<=d<=1024 or 2*n*d>10000000:
        raise ValueError("shared arrival group table exceeds native state bound")
    if source.shape!=delay.shape or source.ndim!=1 or source.dtype not in (torch.int32,torch.int64) or delay.dtype not in (torch.int32,torch.int64) or source.device!=delay.device:
        raise ValueError("shared arrival endpoint metadata mismatch")
    pre=source.cpu().long();dl=delay.cpu().long()
    if not bool(((pre>=0)&(pre<n)&(dl>=1)&(dl<=d)).all()):
        raise ValueError("shared arrival endpoint out of bounds")
    groups=(dl-1)*n+pre
    order=torch.argsort(groups,stable=True)
    ids=groups[order]
    first=torch.ones(ids.shape,dtype=torch.bool)
    first[1:]=ids[1:]!=ids[:-1]
    present=torch.zeros(n*d,dtype=torch.bool)
    representative=torch.zeros(n*d,dtype=torch.int64)
    representative[ids[first]]=order[first]
    present[ids[first]]=True
    if groups.numel() and not torch.equal(groups[representative[groups]],groups):
        raise ValueError("shared arrival representatives invalid")
    return tuple(t.to(source.device).contiguous() for t in (groups,representative,present))


def compress_arrival(ar,groups,representative,present):
    """Only exact equal traces, including the zero sign, are shareable."""
    if ar.ndim!=2 or ar.shape[1]!=groups.numel() or representative.shape!=present.shape:
        raise ValueError("shared arrival state shape mismatch")
    if not groups.numel():return ar.new_zeros((ar.shape[0],representative.numel()))
    values=torch.where(present.unsqueeze(0),ar.index_select(1,representative),0.)
    expanded=values.index_select(1,groups)
    if not bool(((expanded==ar)&(torch.signbit(expanded)==torch.signbit(ar))).all()):
        raise ValueError("checkpoint arrival traces are not exactly factorable by source and delay")
    return values.contiguous()

# Verify immutable private tensors with exact, failure-only device latches.
# Groups limit argument bindings; the caller still synchronizes before gathers.
_GUARD_TYPES={torch.uint8:"u8",torch.int32:"i32",torch.int64:"i64",torch.float32:"f32"}

def native_layout_guard_source(kinds):
    if not 1<=len(kinds)<=8 or any(k not in ("u8","i32","i64","f32") for k in kinds):
        raise ValueError("unsupported native guard group")
    params=[];checks=[]
    for i,k in enumerate(kinds):
        ty={"u8":"uchar","i32":"uint","i64":"uint","f32":"float"}[k]
        params += [f"const device {ty}* a{i} [[buffer({2*i})]]",
                   f"const device {ty}* b{i} [[buffer({2*i+1})]]"]
        if k=="i64":
            eq=f"a{i}[2*j]==b{i}[2*j] && a{i}[2*j+1]==b{i}[2*j+1]"
        elif k=="f32":
            eq=f"a{i}[j]==b{i}[j] && as_type<uint>(a{i}[j])==as_type<uint>(b{i}[j])"
        else: eq=f"a{i}[j]==b{i}[j]"
        checks.append(f"if(j<uint(lengths[{i}]) && !({eq})) invalid=true;")
    params += [f"const device int* lengths [[buffer({2*len(kinds)})]]",
               f"device atomic_int* ok [[buffer({2*len(kinds)+1})]]",
               "uint j [[thread_position_in_grid]]"]
    return ("#include <metal_stdlib>\nusing namespace metal;\n"
            "kernel void check_guard("+", ".join(params)+"){\n"
            "bool invalid=false;\n"+"\n".join(checks)+
            "\nif(invalid)atomic_store_explicit(ok,0,memory_order_relaxed);\n}\n")

@lru_cache(maxsize=32)
def build_native_layout_guard(kinds):
    if not hasattr(torch.mps,"compile_shader"):raise RuntimeError("Metal shader API unavailable")
    return torch.mps.compile_shader(native_layout_guard_source(kinds))

def native_layout_guard(guarded,guards):
    """Verify every original element, including float equality and signed zero.
    Empty pairs have no elements to compare; host metadata has already matched.
    No cached device validity. Each call starts a new failure-only flag.
    """
    if len(guarded)!=len(guards) or not guarded:raise ValueError("native guard length mismatch")
    for a,b in zip(guarded,guards,strict=True):
        if (a.dtype not in _GUARD_TYPES or a.shape!=b.shape or a.dtype!=b.dtype
            or a.device!=b.device or a.device.type!="mps" or not a.is_contiguous() or not b.is_contiguous()
            or a.numel()>=2**30 or a.device!=guarded[0].device):
            raise ValueError("native guard metadata mismatch")
    pairs=[(a,b) for a,b in zip(guarded,guards,strict=True) if a.numel()]
    ok=torch.ones(1,device=guarded[0].device,dtype=torch.int32)
    calls=0
    for start in range(0,len(pairs),8):
        group=pairs[start:start+8]
        kinds=tuple(_GUARD_TYPES[a.dtype] for a,b in group)
        lengths=torch.tensor([a.numel() for a,b in group],dtype=torch.int32,device=ok.device)
        count=max(a.numel() for a,b in group)
        build_native_layout_guard(kinds).check_guard(*(x for pair in group for x in pair),lengths,ok,
            threads=[count,1,1],group_size=[min(count,256),1,1])
        calls+=1
    return (ok==1).all(),calls


class NativeMetalLearningCircuit(PreparedLearningCircuit):
    """Experimental device kernels, no default or checkpoint-format changes."""
    def __init__(self,config,*,skip_zero_reward=True,packed_edge_indices=False,single_pass_projection=False,shared_post_factor=False,budget_identity=False,shared_ring_slot=False,target_major=False,shared_arrival=False,fused_emit_learning=False,aggregate_edge_validity=False,target_block=False,native_guard=False,projection_word=False,ring_mask=False,paired_trace=False,conditional_arrival_store=False,vector_output=False,edge_group_size=256,group_parallel_projection=False,compact_neuron_parameters=False,conditional_projection_store=False,direct_bool_spikes=False,register_bin_projection=False):
        if type(vector_output) is not bool:raise TypeError("vector_output must be boolean")
        self._edge_group_size=checked_edge_group_size(edge_group_size)
        if type(group_parallel_projection) is not bool:raise TypeError("group_parallel_projection must be boolean")
        if group_parallel_projection and not (
                config.max_delay==4 and packed_edge_indices and single_pass_projection and shared_post_factor
                and budget_identity and target_major and aggregate_edge_validity and target_block and projection_word
                and not shared_arrival and not shared_ring_slot and not fused_emit_learning and not paired_trace
                and not ring_mask and not conditional_arrival_store and not vector_output and edge_group_size==256):
            raise ValueError("group-parallel projection requires checked four-delay packed scalar edge256")
        self._group_parallel_projection=group_parallel_projection
        if type(compact_neuron_parameters) is not bool:raise TypeError("compact_neuron_parameters must be boolean")
        if compact_neuron_parameters and not (
                packed_edge_indices and single_pass_projection and shared_post_factor and budget_identity
                and target_major and aggregate_edge_validity and target_block and projection_word
                and not shared_arrival and not shared_ring_slot and not fused_emit_learning and not paired_trace
                and not ring_mask and not conditional_arrival_store and not vector_output
                and not group_parallel_projection and edge_group_size==256):
            raise ValueError("intrinsic dictionary requires checked packed scalar edge256")
        if type(conditional_projection_store) is not bool:raise TypeError("conditional_projection_store must be boolean")
        if conditional_projection_store and not compact_neuron_parameters:
            raise ValueError("conditional projection store requires exact intrinsic dictionary")
        if type(register_bin_projection) is not bool:raise TypeError("register_bin_projection must be boolean")
        if register_bin_projection and (config.max_delay!=4 or not compact_neuron_parameters
                or conditional_projection_store or direct_bool_spikes):
            raise ValueError("register bins require checked four-delay unconditional intrinsic dictionary")
        self._register_bin_projection=register_bin_projection
        self._conditional_projection_store=conditional_projection_store
        self._compact_neuron_parameters=compact_neuron_parameters
        if type(direct_bool_spikes) is not bool:raise TypeError("direct_bool_spikes must be boolean")
        if direct_bool_spikes and (not compact_neuron_parameters or conditional_projection_store):
            raise ValueError("direct bool storage requires exact unconditional intrinsic dictionary")
        self._direct_bool_spikes=direct_bool_spikes
        if (vector_output or self._edge_group_size!=256) and not (
                packed_edge_indices and single_pass_projection and shared_post_factor and budget_identity and target_major
                and aggregate_edge_validity and target_block and projection_word and not shared_arrival
                and not shared_ring_slot and not fused_emit_learning and not paired_trace and not ring_mask
                and not conditional_arrival_store):
            raise ValueError("vector output/edge512 require separate packed scalar learning")
        self._vector_output=vector_output
        if type(conditional_arrival_store) is not bool:raise TypeError("conditional_arrival_store must be boolean")
        if conditional_arrival_store and not (packed_edge_indices and single_pass_projection and shared_post_factor
                and budget_identity and target_major and aggregate_edge_validity and target_block and projection_word
                and not shared_arrival and not shared_ring_slot and not fused_emit_learning and not paired_trace and not ring_mask):
            raise ValueError("conditional arrival requires packed scalar separate edge shader")
        self._conditional_arrival_store=conditional_arrival_store
        if type(paired_trace) is not bool:raise TypeError("paired_trace must be boolean")
        if paired_trace and not (target_major and shared_post_factor and not shared_arrival and not fused_emit_learning):
            raise ValueError("paired trace requires target-major separate shared-post kernel")
        self._paired_trace=paired_trace
        if type(ring_mask) is not bool:raise TypeError("ring_mask must be boolean")
        if ring_mask and (not power_two_ring_size(config.max_delay) or shared_ring_slot or shared_arrival or fused_emit_learning):
            raise ValueError("ring mask requires power-of-two depth and separate nonshared ring kernels")
        self._ring_mask_size=config.max_delay if ring_mask else None
        if type(projection_word) is not bool:raise TypeError("projection_word must be boolean")
        if projection_word and not (target_major and single_pass_projection and not fused_emit_learning and not shared_ring_slot):
            raise ValueError("projection word requires target-major separate single-pass projection")
        if type(native_guard) is not bool:raise TypeError("native_guard must be boolean")
        if native_guard and not target_major:raise ValueError("native guard requires target-major pre-gather validation")
        self._native_guard_enabled=native_guard
        self.last_native_guard_dispatches=0
        if type(target_block) is not bool:raise TypeError("target_block must be boolean")
        if target_block and not (packed_edge_indices and target_major and not shared_ring_slot and not shared_arrival and not fused_emit_learning):
            raise ValueError("target block requires packed target-major separate edge without shared ring/arrival")
        if type(aggregate_edge_validity) is not bool:raise TypeError("aggregate_edge_validity must be boolean")
        if aggregate_edge_validity and fused_emit_learning:raise ValueError("aggregate edge validity requires separate edge dispatch")
        self._aggregate_edge_validity=aggregate_edge_validity
        if type(fused_emit_learning) is not bool:raise TypeError("fused_emit_learning must be boolean")
        if fused_emit_learning and not (packed_edge_indices and single_pass_projection and shared_post_factor and budget_identity and target_major and not shared_ring_slot and not shared_arrival):
            raise ValueError("fused emission requires packed/single/post/budget/target and no shared ring or arrival")
        if type(shared_arrival) is not bool:raise TypeError("shared_arrival must be boolean")
        if type(target_major) is not bool:raise TypeError("target_major must be boolean")
        if type(shared_ring_slot) is not bool:raise TypeError("shared_ring_slot must be boolean")
        self._shared_ring_slot=shared_ring_slot
        if type(budget_identity) is not bool:raise TypeError("budget_identity must be boolean")
        if type(shared_post_factor) is not bool:raise TypeError("shared_post_factor must be boolean")
        self._shared_post_factor=shared_post_factor
        if type(packed_edge_indices) is not bool:raise TypeError("packed_edge_indices must be boolean")
        if type(single_pass_projection) is not bool:raise TypeError("single_pass_projection must be boolean")
        if config.connectivity.device.type!="mps" or not torch.backends.mps.is_available():
            raise ValueError("actual MPS required")
        if config.connectivity.dtype!=torch.float32:
            raise ValueError("native Metal learning requires FP32")
        if os.environ.get("PYTORCH_MPS_FAST_MATH","0")!="0" or os.environ.get("PYTORCH_ENABLE_MPS_FALLBACK","0")!="0":
            raise ValueError("native Metal learning requires precise MPS without fallback")
        super().__init__(config,skip_zero_reward=skip_zero_reward)
        g,p=self._learner.graph,self._learner.config
        layout=projection_layout(g,self._config.delay_steps,self._config.max_delay)
        self._native_layout=(*layout[:4],layout[4].to(torch.uint8).contiguous())
        self._budget_layout=budget_layout(g)
        endpoints=(checked_int32_learning_index(g.pre_indices,0,g.n_pre-1),
            checked_int32_learning_index(g.post_indices,0,g.n_post-1),
            checked_int32_learning_index(torch.tensor(self._learner.delays,dtype=torch.int64,device=g.device),1,self._config.max_delay),
            g.is_inhibitory.to(torch.uint8).contiguous())
        self._target_major_tensors=()
        if target_major:
            order,inverse=target_major_permutation(g.post_indices,g.n_post)
            ptr,degree,key,rows,present=self._native_layout
            bptr,brows=self._budget_layout
            self._native_layout=(ptr,degree,key,remap_edge_rows(rows,order,inverse),present)
            self._budget_layout=(bptr,remap_edge_rows(brows,order,inverse))
            device_order=order.to(g.device).contiguous()
            device_inverse=inverse.to(g.device).contiguous()
            if device_order.numel():
                endpoints=tuple(t.index_select(0,device_order).contiguous() for t in endpoints)
                original=g.weights_nS.index_select(0,device_order).contiguous()
            else:original=g.weights_nS.contiguous().clone()
            self._target_major_tensors=(device_order,device_inverse,original)
        projection_bits=None
        if projection_word:
            ptr,degree,key,rows,present=self._native_layout
            bptr,_=self._budget_layout
            key,projection_bits=pack_projection_word(ptr,degree,key,rows,bptr,g.n_pre,self._config.max_delay,g.edge_count)
            self._native_layout=(ptr,degree,key,bptr,present)
        self._projection_group_tensors=()
        if group_parallel_projection:
            ptr,degree,key,bptr,present=self._native_layout
            self._projection_group_tensors=(pack_projection_group_ends(ptr,degree,key,bptr,present,
                g.n_pre,self._config.max_delay,g.edge_count,projection_bits),)
        self._shared_arrival_tensors=dense_arrival_layout(endpoints[0],endpoints[2],g.n_pre,self._config.max_delay) if shared_arrival else ()
        self._native_endpoints=endpoints
        self._target_block_bases=()
        block_bits=None
        if target_block:
            word,base,block_bits=pack_target_block_edges(*endpoints,g.n_pre,self._config.max_delay)
            self._packed_edges=(word,)
            self._target_block_bases=(base,)
        else:
            self._packed_edges=(pack_metal_learning_edges(endpoints[0],endpoints[2],endpoints[3],g.n_pre,self._config.max_delay),) if packed_edge_indices else ()
        self._native_guard=tuple(t.clone() for t in (*self._native_layout,*self._budget_layout,*endpoints,*self._packed_edges,*self._target_block_bases,*self._shared_arrival_tensors,*self._projection_group_tensors,*self._target_major_tensors))
        self._native_table=torch.stack([getattr(self._parameters,f.name) for f in fields(AdExParameters)]).contiguous()
        self._table_guard=self._native_table.clone()
        self._intrinsic_table_tensors=compress_neuron_parameter_table(self._native_table) if compact_neuron_parameters else ()
        self._intrinsic_table_guard=tuple(t.clone() for t in self._intrinsic_table_tensors)
        intrinsic_count=self._intrinsic_table_tensors[0].shape[1] if self._intrinsic_table_tensors else None
        c=self._config.conductance
        reward=isinstance(self._learner,DelayedThreeFactorSTDP)
        if self._paired_trace and not reward:raise ValueError("paired trace requires reward plasticity")
        rp=self._learner.reward_parameters if reward else None
        self._native_budget=reward and self._learner.budget is not None
        budget=float(self._learner.budget) if self._native_budget else 0.
        dt=self._config.dt_ms
        constants=(float(self._decay_exc),float(self._decay_inh),c.excitatory_reversal_mV,c.inhibitory_reversal_mV,
            dt/self._config.substeps,math.exp(-dt/p.tau_plus_ms),math.exp(-dt/p.tau_minus_ms),
            math.exp(-dt/rp.tau_eligibility_ms) if reward else 1.,p.a_plus,p.a_minus,
            rp.learning_rate if reward else 0.,p.weight_min,p.weight_max,budget,budget*(16*torch.finfo(torch.float32).eps))
        if not all(math.isfinite(x) and abs(x)<=torch.finfo(torch.float32).max for x in constants):
            raise ValueError("native learning constants not representable")
        self._constants=self._native_table.new_tensor(constants)
        self._constants_guard=self._constants.clone()
        self._fused_emit_learning=fused_emit_learning and g.edge_count>0
        self._library=build_metal_learning(packed_edge_indices,single_pass_projection,shared_post_factor,budget_identity,shared_ring_slot,shared_arrival,self._fused_emit_learning,aggregate_edge_validity,block_bits,projection_bits,self._ring_mask_size,self._paired_trace,self._conditional_arrival_store,self._vector_output,self._group_parallel_projection,intrinsic_count,self._conditional_projection_store,self._register_bin_projection)
        self.last_native_dispatches=0
        self.native_chunk_calls=0
        self.native_steps=0

    def _run_tensor_chunk(self,current_pA,neural,syn,pending_exc,pending_inh,plasticity,*,start,modulator,reward_active):
        steps,batch,n=current_pA.shape
        rings=pending_exc.shape[0];g=self._config.connectivity;e=g.edge_count
        if self._group_parallel_projection and rings!=4:raise ValueError("group-parallel ring depth mismatch")
        if self._ring_mask_size is not None and rings!=self._ring_mask_size:
            raise ValueError("ring mask runtime depth mismatch")
        if batch!=1 or not 1<=n<=1048576 or not 1<=steps<=1000000 or n*steps*4>=2**31 or not 1<=rings<=1024 or n*rings*2>=2**31 or not 1<=self._config.substeps<=1000000 or not 0<=e<2**31:
            raise ValueError("native Metal learning batch one/int32 bounds")
        reward=isinstance(self._learner,DelayedThreeFactorSTDP)
        modes=[(1 if reward_active is not None and not reward_active[i] else 2) if reward else 0 for i in range(steps)]
        owned=(*self._native_layout,*self._budget_layout,*self._native_endpoints,*self._packed_edges,*self._target_block_bases,*self._shared_arrival_tensors,*self._projection_group_tensors,*self._target_major_tensors)
        guarded=(*owned,self._native_table,self._constants,*self._intrinsic_table_tensors)
        guards=(*self._native_guard,self._table_guard,self._constants_guard,*self._intrinsic_table_guard)
        # Structural layout corruption fails before any shader could index it.
        if any(t.shape!=u.shape or t.dtype!=u.dtype or t.device!=u.device or not t.is_contiguous() for t,u in zip(guarded,guards,strict=True)):
            raise ValueError("native Metal learning layout metadata mismatch")
        self.last_native_guard_dispatches=0
        if self._native_guard_enabled:
            layout_ok,self.last_native_guard_dispatches=native_layout_guard(guarded,guards)
        else:
            layout_ok=torch.stack(tuple((t==u).all() for t,u in zip(guarded,guards,strict=True))).all()
            layout_ok=layout_ok & (torch.signbit(self._native_table)==torch.signbit(self._table_guard)).all() & (torch.signbit(self._constants)==torch.signbit(self._constants_guard)).all()
            if self._intrinsic_table_tensors:
                layout_ok=layout_ok & (torch.signbit(self._intrinsic_table_tensors[0])==torch.signbit(self._intrinsic_table_guard[0])).all()
            if self._target_major_tensors:
                layout_ok=layout_ok & (torch.signbit(self._target_major_tensors[2])==torch.signbit(self._native_guard[-1])).all()
        if self._target_major_tensors:
            # New permutation indices must be checked before device gathers.
            if not bool(layout_ok):raise ValueError("native Metal chunk rejected: target-major layout corrupted")
            order,inverse,original=self._target_major_tensors
        else:
            order=inverse=None
            original=g.weights_nS.contiguous()
        def copy_edge(t):
            return t.contiguous().clone() if order is None or not e else t.index_select(-1,order).contiguous()
        state=torch.cat((neural.voltage_mV,neural.adaptation_pA,syn.excitatory_nS,syn.inhibitory_nS)).contiguous()
        pe=pending_exc.contiguous().clone();pi=pending_inh.contiguous().clone()
        ar=copy_edge(plasticity.arrival_trace)
        arrival_extra=edge_extra=()
        if self._shared_arrival_tensors:
            if not self._target_major_tensors and not bool(layout_ok):
                raise ValueError("native Metal chunk rejected: shared arrival layout corrupted")
            groups,representative,present_groups=self._shared_arrival_tensors
            ar=compress_arrival(ar,groups,representative,present_groups)
            decayed=current_pA.new_empty(ar.shape)
            arrival_extra=(ar,decayed)
            edge_extra=(decayed,)
        post=plasticity.post_trace.contiguous().clone()
        postarg=current_pA.new_empty((n,)) if self._shared_post_factor else post
        post_extra=(postarg,) if self._shared_post_factor else ()
        weights=copy_edge(plasticity.weights_nS)
        history=plasticity.spike_history.to(torch.uint8).contiguous().clone()
        el=copy_edge(plasticity.eligibility) if reward else current_pA.new_empty((0,))
        if self._paired_trace:
            # Owning private contiguous float2 elements; canonical state
            # stays as separate tensors at every public checkpoint.
            ar=torch.stack((ar,el),dim=-1).contiguous()
            el=current_pA.new_empty((0,))
        signal=modulator.contiguous() if reward else current_pA.new_zeros((steps,1))
        out=current_pA.new_empty((steps,1,n,4) if self._vector_output else (4,steps,1,n))
        if self._direct_bool_spikes:
            # The uchar shader writes exactly 0/1 into an alias of the
            # canonical bool output, avoiding a full trace-sized conversion.
            spikes_bool=torch.empty((steps,1,n),device=g.device,dtype=torch.bool)
            spikes=spikes_bool.view(torch.uint8)
        else:
            spikes=torch.empty((steps,1,n),device=g.device,dtype=torch.uint8)
        vn=torch.ones(n,device=g.device,dtype=torch.int32)
        ve=torch.ones(1 if self._aggregate_edge_validity else max(1,e),device=g.device,dtype=torch.int32)
        ptr,degree,key,rows,present=self._native_layout
        bptr,brows=self._budget_layout
        source,target,delay,inh=self._native_endpoints
        edge_target=self._target_block_bases[0] if self._target_block_bases else target
        # Metal cannot bind an empty buffer, including pair-rule eligibility.
        dummy=current_pA.new_zeros(1)
        warg=weights if e else dummy
        elarg=el if el.numel() else dummy
        shape=torch.tensor([n,rings,start%rings,steps,self._config.substeps,e,key.numel()],device=g.device,dtype=torch.int32)
        times=(ring_step_table(start,steps,rings,g.device) if self._shared_ring_slot else
               torch.arange(steps,device=g.device,dtype=torch.int32))
        mode_table=torch.tensor(modes,device=g.device,dtype=torch.int32)
        drive=current_pA.contiguous()
        dispatch=0
        nt={"threads":[n,1,1],"group_size":[min(n,128),1,1]}
        et={"threads":[e,1,1],"group_size":[min(e,self._edge_group_size),1,1]}
        pt={"threads":[n*8,1,1],"group_size":[min(n,128),1,1]} if self._group_parallel_projection else nt
        params=self._intrinsic_table_tensors[0] if self._intrinsic_table_tensors else self._native_table
        param_extra=self._intrinsic_table_tensors[1:] if self._intrinsic_table_tensors else ()
        for t,mode in enumerate(modes):
            step=times[t:t+1]
            self._library.integrate_step(state,drive,params,pe,pi,spikes,out,vn,shape,self._constants,step,history,post,*post_extra,*arrival_extra,*param_extra,**nt)
            emit_extra=(history,ar,postarg,elarg,original,self._packed_edges[0],target,signal,ve,self._constants,mode_table) if self._fused_emit_learning else ()
            self._library.emit_project(spikes,warg,ptr,degree,key,rows,present,pe,pi,vn,shape,step,*emit_extra,*self._projection_group_tensors,**pt)
            dispatch+=2
            if e and not self._fused_emit_learning:
                if self._packed_edges:
                    self._library.update_edge(spikes,history,ar,postarg,weights,elarg,original,self._packed_edges[0],edge_target,signal,ve,shape,self._constants,step,mode_table,*edge_extra,**et)
                else:
                    self._library.update_edge(spikes,history,ar,postarg,weights,elarg,original,source,target,delay,inh,signal,ve,shape,self._constants,step,mode_table,*edge_extra,**et)
                dispatch+=1
            if e and self._native_budget and mode==2:
                self._library.apply_budget(weights,original,inh,target,bptr,brows,signal,vn,shape,self._constants,step,**nt)
                dispatch+=1
        self._library.finish_post_history(spikes,history,post,vn,shape,self._constants,**nt)
        self.last_native_dispatches=dispatch+1
        self.native_chunk_calls+=1;self.native_steps+=steps
        v,w,ec,ic=out.unbind(-1 if self._vector_output else 0)
        neural=AdExState(state[0:1],state[1:2]);syn=ConductanceState(state[2:3],state[3:4])
        if self._shared_arrival_tensors:
            ar=ar.index_select(1,groups).contiguous() if e else ar.new_empty((1,0))
        if self._paired_trace:
            ar,el=ar.unbind(-1)
        if inverse is not None and e:
            ar=ar.index_select(-1,inverse).contiguous()
            weights=weights.index_select(-1,inverse).contiguous()
            if reward:el=el.index_select(-1,inverse).contiguous()
        plasticity=(DelayedThreeFactorSTDPState(ar,post,weights,history.bool(),el) if reward else DelayedPairSTDPState(ar,post,weights,history.bool()))
        valid=layout_ok&(vn==1).all()&(ve==1).all()&torch.isfinite(pe).all()&torch.isfinite(pi).all()&(pe>=0).all()&(pi>=0).all()
        return v,w,spikes_bool if self._direct_bool_spikes else spikes.bool(),ec,ic,neural,syn,pe,pi,plasticity,valid
