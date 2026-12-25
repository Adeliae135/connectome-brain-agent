"""Window-local degree sorting for exact canonical-target SELL layout."""
from __future__ import annotations

from dataclasses import replace
import torch
from evaluation.metal_sell_circuit import sell_layout


def degree_permutation(lengths,window=256):
    if lengths.ndim!=1 or lengths.numel()<1 or lengths.dtype!=torch.int64 or lengths.device.type!="cpu":
        raise ValueError("lengths must be a nonempty CPU int64 vector")
    if type(window) is not int or window not in (64,128,256,512):
        raise ValueError("unsupported degree window")
    if bool((lengths<0).any()):
        raise ValueError("nonnegative lengths required")
    n=lengths.numel()
    capacity=((n+window-1)//window)*window
    padded=torch.full((capacity,),-1,dtype=torch.long)
    padded[:n]=lengths
    sorted_local=torch.argsort(padded.reshape(-1,window),dim=1,descending=True,stable=True)
    bases=torch.arange(capacity//window,dtype=torch.long).unsqueeze(1)*window
    forward=(sorted_local+bases).reshape(-1)[:n].contiguous()
    if not torch.equal(torch.sort(forward).values,torch.arange(n)):
        raise ValueError("non-bijective row permutation")
    inverse=torch.empty_like(forward)
    inverse[forward]=torch.arange(n)
    assert torch.equal(inverse[forward],torch.arange(n))
    return forward,inverse


def degree_balanced_layout(graph,delays,max_delay,*,window=256):
    """Only remap target rows: source IDs and per-target group order unchanged."""
    n=graph.n_post
    if graph.n_pre!=n:
        raise ValueError("degree-balanced recurrent square graph required")
    post=graph.post_indices.cpu().long()
    lengths=torch.bincount(post,minlength=n)
    forward,inverse=degree_permutation(lengths,window)
    target=inverse[post].to(graph.device)
    remapped=replace(graph,post_indices=target)
    ptr,degree,key,weights=sell_layout(remapped,delays,max_delay)
    if not torch.equal(degree.cpu().long(),lengths[forward]):
        raise RuntimeError("degree-balanced SELL length mismatch")
    # Row-length array extended with canonical mapping and inverse in int32.
    pre=torch.cat((degree,forward.to(graph.device,dtype=torch.int32),inverse.to(graph.device,dtype=torch.int32))).contiguous()
    return ptr,pre,key,weights
