"""Exact packed canonical CUDA edge metadata, reusing the private delay tensor."""


def packed_update_edge_source(source):
    """Decode only update_edge metadata; keep budget canonical and FP32 order."""
    a=source.index("__global__ void update_edge(")
    b=source.index("\n}",a)+2
    edge=source[a:b]
    old="    int64_t i=source[j],k=target[j],d=delay[j];"
    new="""    int64_t encoded=delay[j];
    if(encoded<0||(encoded>>51)!=0){valid[j]=false;return;}
    int64_t i=encoded&1048575,k=(encoded>>20)&1048575,d=((encoded>>40)&1023)+1;"""
    old_inh="    bool inh=inhibitory[j];"
    new_inh="    bool inh=((encoded>>50)&1)!=0;"
    guard="if(i<0||i>=s.n||k<0||k>=s.n||d<1||d>s.d){valid[j]=false;return;}"
    if edge.count(old)!=1 or edge.count(old_inh)!=1 or edge.count(guard)!=1:
        raise RuntimeError("checked CUDA packed edge domain anchors changed")
    # The existing delay argument is only used by this local rule. It is
    # still a checked contiguous int64 tensor in the same ABI slot.
    if source.count("delay.data_ptr<int64_t>()")!=1 or source.count("check_projection_tensor(delay,{e},at::kLong,device)")!=1 or source.count("delay[j]")!=1:
        raise RuntimeError("unexpected independent usage of canonical delay")
    return source[:a]+edge.replace(old,new).replace(old_inh,new_inh)+source[b:]


def pack_edge_word(pre,post,delay,inhibitory):
    """Bounded integer scalar reference, not a measured memory operation."""
    if any(type(x) is not int for x in (pre,post,delay)) or type(inhibitory) is not bool or not (
            0<=pre<2**20 and 0<=post<2**20 and 1<=delay<=1024):
        raise ValueError("invalid canonical edge fields for 51-bit encoding")
    return pre|(post<<20)|((delay-1)<<40)|(int(inhibitory)<<50)


def unpack_edge_word(word):
    if type(word) is not int or not 0<=word<2**51:
        raise ValueError("invalid or reserved packed edge bits")
    return word&1048575,(word>>20)&1048575,((word>>40)&1023)+1,bool((word>>50)&1)
