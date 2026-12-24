"""Experimental fixed-layout incoming-degree projection; no padded edges."""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
import torch

MAX_BUCKETS=8

@dataclass(frozen=True)
class Bucket:
    destinations: torch.Tensor
    rows: torch.Tensor
    pre: torch.Tensor
    fixed_weights: torch.Tensor
    degree: int


def build_buckets(graph, index):
    """Stable per-target row lists, sorted by target and grouped by degree.

    An irregular group with too many distinct nonzero degrees uses the
    original dense projection. Layout never caches learned weights.
    """
    by_target=defaultdict(list)
    for row,target in zip(index.cpu().tolist(),graph.post_indices.index_select(0,index).cpu().tolist(),strict=True):
        by_target[target].append(row)
    by_degree=defaultdict(list)
    for target in sorted(by_target):
        by_degree[len(by_target[target])].append(target)
    if len(by_degree)>MAX_BUCKETS:
        return None
    buckets=[]
    for degree,targets in sorted(by_degree.items()):
        ids=[r for target in targets for r in by_target[target]]
        rows=torch.tensor(ids,dtype=torch.int64,device=graph.device)
        dest=torch.tensor(targets,dtype=torch.int64,device=graph.device)
        buckets.append(Bucket(dest,rows,graph.pre_indices.index_select(0,rows),
                              graph.weights_nS.index_select(0,rows),degree))
    return tuple(buckets)


def project_buckets(current,emitted,plasticity,buckets):
    """Fresh sums only. Unique destinations avoid overlapping scatter writes.

    Summation may reassociate compared to index_add; existing circuit
    trace, spikes and checkpoint parity must pass before any adoption.
    """
    projected=current.new_zeros(current.shape)
    batch=current.shape[0]
    for b in buckets:
        local=b.fixed_weights if plasticity is None else plasticity.weights_nS.index_select(1,b.rows)
        inc=emitted.index_select(1,b.pre).to(local.dtype)*local
        # No padding or dropped duplicates. Every original edge contributes.
        values=inc.reshape(batch,b.destinations.numel(),b.degree).sum(dim=-1)
        projected.index_copy_(1,b.destinations,values)
    return projected


def layout_stats(groups,buckets):
    active=0
    total=0
    fallback=0
    stored=0
    for (_,_,rows,*_),bs in zip(groups,buckets,strict=True):
        total+=rows.numel()
        if bs is None:
            fallback+=1
            continue
        active+=sum(b.rows.numel() for b in bs)
        stored+=sum(t.numel()*t.element_size() for b in bs for t in (b.destinations,b.rows,b.pre,b.fixed_weights))
    return {"bucket_edges":active,"total_edges":total,"fallback_groups":fallback,
            "group_count":len(groups),"extra_static_tensor_bytes":stored}
