"""Reuse the checked per-step host phase in the CUDA local-learning edge kernel."""


def edge_phase_wrap_source(source):
    """Replace only the edge's runtime ring modulo with an exact cyclic wrap.

    The host already computes es.step = (start + step) % d, with validated
    0 <= start < d, 0 <= step < t <= 1,000,000 and 1 <= d <= 1024.
    Edge delay is independently checked before using it. Thus phase-delay
    is in [-d,d-2], and at most one addition of d yields exactly the
    old nonnegative modulo. No arithmetic or state update is rearranged.
    """
    a = source.index("__global__ void update_edge(")
    b = source.index("\n}",a) + 2
    kernel = source[a:b]
    signature = "NeuralShape s,LearningConstants c,int t,int mode){"
    old = "    int64_t slot=(s.start+t+s.d-d)%s.d;"
    new = "    int64_t slot=phase-d;\n    if(slot<0)slot+=s.d;"
    bounds = "if(i<0||i>=s.n||k<0||k>=s.n||d<1||d>s.d){valid[j]=false;return;}"
    if kernel.count(signature) != 1 or kernel.count(old) != 1 or (
            kernel.count(bounds) != 1 or kernel.index(bounds) >= kernel.index(old)):
        raise RuntimeError("checked CUDA edge-delay/phase anchors changed")
    kernel = kernel.replace(signature, "NeuralShape s,LearningConstants c,int t,int mode,int64_t phase){").replace(old,new)
    changed = source[:a] + kernel + source[b:]
    host_phase = "EmitShape es={1,n,e,d,slots,(start+step)%d};"
    host_call = "inhibitory.data_ptr<bool>(),reward.data_ptr<float>(),valid_edge.data_ptr<bool>(),s,lc,step,mode);"
    if changed.count(host_phase) != 1 or changed.count(host_call) != 1 or changed.index(host_phase) >= changed.index(host_call):
        raise RuntimeError("checked CUDA host phase/dispatch anchors changed")
    return changed.replace(host_call,host_call.replace("step,mode);","step,mode,es.step);"))


def wrapped_slot(phase, delay, depth):
    """Exact bounded integer reference for host-side proof, not a GPU timing."""
    if any(type(x) is not int for x in (phase,delay,depth)) or not (
            1 <= depth <= 1024 and 0 <= phase < depth and 1 <= delay <= depth):
        raise ValueError("checked phase/delay domain required")
    slot = phase - delay
    return slot + depth if slot < 0 else slot
