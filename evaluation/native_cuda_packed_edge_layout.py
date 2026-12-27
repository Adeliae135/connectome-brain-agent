"""Build and exact-roundtrip the candidate's private packed delay replacement."""


def packed_edge_metadata(graph,delay,depth):
    import torch
    e=graph.edge_count;n=graph.n_pre;m=graph.n_post
    pre=graph.pre_indices.detach().cpu()
    post=graph.post_indices.detach().cpu()
    dl=delay.detach().cpu()
    inh=graph.is_inhibitory.detach().cpu()
    if not (0<n<=1048576 and 0<m<=1048576 and type(depth) is int and 1<=depth<=1024 and
            pre.dtype==post.dtype==dl.dtype==torch.int64 and inh.dtype==torch.bool and
            all(tuple(x.shape)==(e,) for x in (pre,post,dl,inh))):
        raise ValueError("invalid canonical edge metadata dimensions or dtype")
    if not bool(((pre>=0)&(pre<n)&(post>=0)&(post<m)&(dl>=1)&(dl<=depth)).all()):
        raise ValueError("canonical edge metadata outside checked domain")
    packed=(pre|(post<<20)|((dl-1)<<40)|(inh.long()<<50)).contiguous()
    if not bool(((packed>=0)&((packed>>51)==0)).all()):
        raise ValueError("packed edge reserved bits not zero")
    if not (torch.equal(packed&1048575,pre) and torch.equal((packed>>20)&1048575,post) and
            torch.equal(((packed>>40)&1023)+1,dl) and torch.equal(((packed>>50)&1).bool(),inh)):
        raise ValueError("canonical edge metadata roundtrip failed")
    return packed.to(graph.device).contiguous()
