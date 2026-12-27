"""Isolate the exact common zero-reward update_edge branch as a CUDA kernel."""


def zero_reward_edge_source(source):
    """Keep modes 0/2 unchanged; specialize only host-verified learning mode 1.

    The original mode-1 branch already inherits the prior checked weights
    and budget. This transformation does NOT remove an executed weight
    load, eligibility update or validation; it makes the existing branch
    explicit and omits arguments that branch cannot read.
    """
    a=source.index("__global__ void update_edge(")
    b=source.index("\n}",a)+2
    edge=source[a:b]
    head="""__global__ void update_edge(const bool* sp,const bool* history,float* arrival,const float* post,
    float* weights,float* eligibility,const float* original,const int64_t* source,const int64_t* target,
    const int64_t* delay,const bool* inhibitory,const float* reward,bool* valid,
    NeuralShape s,LearningConstants c,int t,int mode){"""
    fast_head="""__global__ void update_edge_zero_reward(const bool* sp,const bool* history,float* arrival,const float* post,
    float* eligibility,const int64_t* source,const int64_t* target,
    const int64_t* delay,const bool* inhibitory,bool* valid,
    NeuralShape s,LearningConstants c,int t){"""
    mode_block="""    if(mode==0){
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
    }"""
    fast_block="""    float el=inh?0.0f:(eligibility[j]*c.de)+delta;
    eligibility[j]=el;
    ok=ok&&isfinite(el)&&(!inh||el==0.0f);
    // Mode 1 inherits the prior checked unchanged weight/budget state."""
    if edge.count(head)!=1 or edge.count(mode_block)!=1:
        raise RuntimeError("checked CUDA zero-reward edge anchors changed")
    fast=edge.replace(head,fast_head).replace(mode_block,fast_block)
    changed=source[:b]+"\n"+fast+source[b:]
    dispatch="""            update_edge<<<(e+edge_threads-1)/edge_threads,edge_threads,0,stream>>>(
                spikes.data_ptr<bool>(),history.data_ptr<bool>(),arrival.data_ptr<float>(),post.data_ptr<float>(),
                weights.data_ptr<float>(),eligibility.data_ptr<float>(),original.data_ptr<float>(),
                source.data_ptr<int64_t>(),target.data_ptr<int64_t>(),delay.data_ptr<int64_t>(),
                inhibitory.data_ptr<bool>(),reward.data_ptr<float>(),valid_edge.data_ptr<bool>(),s,lc,step,mode);"""
    fast_dispatch="""            if(mode==1){
                update_edge_zero_reward<<<(e+edge_threads-1)/edge_threads,edge_threads,0,stream>>>(
                    spikes.data_ptr<bool>(),history.data_ptr<bool>(),arrival.data_ptr<float>(),post.data_ptr<float>(),
                    eligibility.data_ptr<float>(),source.data_ptr<int64_t>(),target.data_ptr<int64_t>(),
                    delay.data_ptr<int64_t>(),inhibitory.data_ptr<bool>(),valid_edge.data_ptr<bool>(),s,lc,step);
            }else{
"""+ "\n".join("    "+line for line in dispatch.splitlines())+"""
            }"""
    if changed.count(dispatch)!=1:
        raise RuntimeError("checked CUDA zero-reward host dispatch anchor changed")
    return changed.replace(dispatch,fast_dispatch)
