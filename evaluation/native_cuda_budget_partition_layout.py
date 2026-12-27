"""Construct the candidate's guarded stable budget partition, not a new graph."""


def partitioned_budget_layout(graph,original):
    import torch
    ptr,old_rows=original
    n,e=graph.n_post,graph.edge_count
    post=graph.post_indices.detach().cpu()
    inh=graph.is_inhibitory.detach().cpu()
    if not (post.dtype==torch.int64 and inh.dtype==torch.bool and
            tuple(post.shape)==(e,) and tuple(inh.shape)==(e,) and 0<n<=1048576 and e<2**31):
        raise ValueError("invalid canonical budget metadata")
    if not bool(((post>=0)&(post<n)).all()):
        raise ValueError("invalid target domain")
    if not (ptr.dtype==torch.int32 and old_rows.dtype==torch.int32 and
            tuple(ptr.shape)==(n+1,) and tuple(old_rows.shape)==(e,)):
        raise ValueError("invalid original budget layout")
    old=old_rows.detach().cpu().long()
    expected_ptr=torch.cat((torch.zeros(1,dtype=torch.long),torch.bincount(post,minlength=n).cumsum(0)))
    if not torch.equal(ptr.detach().cpu().long(),expected_ptr) or not bool(((old>=0)&(old<e)).all()):
        raise ValueError("invalid target budget rows")
    # Refuse an altered original target-major row order, including an
    # invalid cross-target interleaving between the two polarities.
    old_target=post[old]
    if not torch.equal(torch.bincount(old_target,minlength=n),expected_ptr[1:]-expected_ptr[:-1]):
        raise ValueError("original target ownership changed")
    if e>1 and not bool(((old_target[1:]>old_target[:-1])|
            ((old_target[1:]==old_target[:-1])&(old[1:]>old[:-1]))).all()):
        raise ValueError("original canonical target-order changed")
    # Stable sorting canonical row IDs by (target, polarity) gives a
    # bijection. Verify exact stable relation against *both* subsequences
    # of the previously checked target-major layout, including signed type.
    rows=torch.argsort(post*2+inh.long(),stable=True)
    if not torch.equal(rows[~inh[rows]],old[~inh[old]]) or not torch.equal(rows[inh[rows]],old[inh[old]]):
        raise ValueError("canonical order/edge ownership changed")
    target=post[rows]
    if not torch.equal(torch.bincount(target,minlength=n),expected_ptr[1:]-expected_ptr[:-1]):
        raise ValueError("partition target boundaries changed")
    narrowed=rows.to(dtype=torch.int32)
    if not torch.equal(narrowed.long(),rows):raise ValueError("partition row narrowing failed")
    return ptr,narrowed.to(graph.device).contiguous()
