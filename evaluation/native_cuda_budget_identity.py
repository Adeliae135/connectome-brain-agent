"""Exact CUDA budget identity fast path and optional non-timed count probe."""


def budget_identity_source(source):
    start = source.index("__global__ void apply_budget(")
    end = source.index("\n}", start) + 2
    stage = source[start:end]
    edits = (
        ("float total=0.0f;\n    for(int j=begin;j<end;++j){",
         "float total=0.0f;bool identity_ok=true;\n    for(int j=begin;j<end;++j){"),
        ("        total=total+(inhibitory[row]?0.0f:weights[row]);",
         """        bool inh=inhibitory[row];float w=weights[row];
        total=total+(inh?0.0f:w);
        identity_ok=identity_ok&&isfinite(w)&&(inh?w==original[row]:(w>=c.lo&&w<=c.hi));"""),
        ("    float result=0.0f;\n    for(int j=begin;j<end;++j){",
         """    if(factor==1.0f){
        // Multiplication by exactly +1 preserves finite FP32 bits, including
        // signed zero; the second ordered reduction is the same total.
        valid[i]=valid[i]&&ok&&identity_ok&&(total-c.budget<=c.tolerance);
        return;
    }
    // Identity-only checks on unscaled weights must not constrain this path.
    float result=0.0f;
    for(int j=begin;j<end;++j){"""),
    )
    for old,new in edits:
        if stage.count(old)!=1:
            raise RuntimeError("checked CUDA budget identity source anchors changed")
        stage=stage.replace(old,new)
    return source[:start]+stage+source[end:]


def budget_profile_source(source, signature):
    """Instrument only a separate compiled diagnostic, one byte/step/target.

    0 means no budget call, 1 exact +1 factor, 2 nonidentity factor.
    Not part of benchmark timing and no state/checkpoint format change.
    """
    start=source.index("__global__ void apply_budget(")
    end=source.index("\n}",start)+2
    stage=source[start:end]
    edits=(
        ("NeuralShape s,LearningConstants c,int t){",
         "NeuralShape s,LearningConstants c,int t,uint8_t* budget_flags){"),
        ("    if(factor==1.0f){",
         "    budget_flags[t*s.n+i]=factor==1.0f?1:2;\n    if(factor==1.0f){"),
    )
    for old,new in edits:
        if stage.count(old)!=1:
            raise RuntimeError("checked CUDA budget diagnostic stage anchor changed")
        stage=stage.replace(old,new)
    source=source[:start]+stage+source[end:]
    if not signature.endswith("constants)") or source.count(signature)!=1:
        raise RuntimeError("native CUDA budget diagnostic signature anchor changed")
    profile_signature=signature[:-1]+",torch::Tensor budget_flags)"
    source=source.replace(signature,profile_signature)
    changes=(
        ('    TORCH_CHECK(!budget_enabled||reward_mode,"budget requires reward learning");',
         '    TORCH_CHECK(!budget_enabled||reward_mode,"budget requires reward learning");\n'
         '    TORCH_CHECK(budget_enabled&&t<=32,"budget diagnostic requires competitive learning and at most 32 steps");'),
        ('    check_projection_tensor(valid_neuron,{n},at::kBool,device);check_projection_tensor(valid_edge,{e},at::kBool,device);',
         '    check_projection_tensor(valid_neuron,{n},at::kBool,device);check_projection_tensor(valid_edge,{e},at::kBool,device);\n'
         '    check_projection_tensor(budget_flags,{t,n},at::kByte,device);'),
        ('bptr.data_ptr<int>(),brows.data_ptr<int>(),reward.data_ptr<float>(),valid_neuron.data_ptr<bool>(),s,lc,step);',
         'bptr.data_ptr<int>(),brows.data_ptr<int>(),reward.data_ptr<float>(),valid_neuron.data_ptr<bool>(),s,lc,step,budget_flags.data_ptr<uint8_t>());'),
    )
    for old,new in changes:
        if source.count(old)!=1:
            raise RuntimeError("checked CUDA budget diagnostic launch anchor changed")
        source=source.replace(old,new)
    return source,profile_signature


def summarize_counts(identity_targets, scaled_targets, nonzero_targets,
                     identity_edges, scaled_edges, rewarded, neurons, edges):
    """Reject incomplete/unknown flags; report counts for each rewarded step."""
    lengths={len(v) for v in (identity_targets,scaled_targets,nonzero_targets,
                                 identity_edges,scaled_edges,rewarded)}
    if len(lengths)!=1 or not 1<=len(rewarded)<=32 or type(neurons) is not int or neurons<1 or type(edges) is not int or edges<0:
        raise ValueError("invalid bounded budget diagnostic")
    result=[]
    for step,(a,b,nz,ae,be,on) in enumerate(zip(identity_targets,scaled_targets,nonzero_targets,
                                               identity_edges,scaled_edges,rewarded,strict=True)):
        if type(on) is not bool or any(type(v) is not int or v<0 for v in (a,b,nz,ae,be)):
            raise ValueError("invalid budget diagnostic count")
        n=neurons if on else 0
        e=edges if on else 0
        if nz!=n or a+b!=n or ae+be!=e or (a==0 and ae!=0) or (b==0 and be!=0):
            raise ValueError("incomplete or unknown budget diagnostic marker")
        if on:
            result.append({"step":step,"identity_targets":a,"scaled_targets":b,
                           "identity_edges":ae,"scaled_edges":be})
    return result
