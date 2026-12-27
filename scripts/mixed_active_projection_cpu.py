"""Explicit degree-aware CPU selector, not an engine/default mode.

The frozen policy uses *actual* outgoing row cardinality per emitted batch
row. CSR retains original expansion/sort; mask retains #554 active-row
compaction. All normal state/checkpoint and signed-zero guards stay intact.
"""
from __future__ import annotations
from hashlib import sha1
from pathlib import Path
import torch
from scripts import active_mask_compaction_cpu as stable

ROOT=Path(__file__).resolve().parents[1]
THRESHOLD_DENOMINATOR=16
DEPENDENCY_BLOBS={"scripts/active_mask_compaction_cpu.py":"444e807a4c355027af8d24e29d5222075c16c5ea"}


def verify_dependencies(root=ROOT):
    for path,want in DEPENDENCY_BLOBS.items():
        b=(root/path).read_bytes()
        if sha1(b"blob "+str(len(b)).encode()+b"\0"+b).hexdigest()!=want:
            raise RuntimeError("mixed active projection dependency drift: "+path)


class _MixedProjection:
    def _seal_mask_layout(self):
        # Parent's complete fused-index and group admission remains exact.
        super()._seal_mask_layout()
        g=self._config.connectivity
        expected_order=torch.argsort(g.pre_indices,stable=True)
        counts=torch.bincount(g.pre_indices,minlength=g.n_pre)
        expected_ptr=torch.cat((torch.zeros(1,dtype=torch.int64,device=g.device),counts.cumsum(0)))
        def same(a,b):
            return (a.dtype==torch.int64 and a.device==b.device and a.shape==b.shape
                    and a.is_contiguous() and torch.equal(a,b))
        if (not same(self._global_order,expected_order)
                or not same(self._global_ptr,expected_ptr)
                or int(expected_ptr[-1])!=g.edge_count):
            raise ValueError("mixed CSR layout differs from canonical source")
        self._mixed_order_guard=expected_order.detach().clone().contiguous()
        self._mixed_ptr_guard=expected_ptr.detach().clone().contiguous()

    def _check_static_graph(self):
        super()._check_static_graph()
        # Keep all original graph and #554 mask guards. These new exact
        # private CSR guards also count in the full warmed boundary timing.
        for attr,guard in ((self._global_order,self._mixed_order_guard),
                           (self._global_ptr,self._mixed_ptr_guard)):
            if (attr.dtype!=guard.dtype or attr.device!=guard.device or attr.shape!=guard.shape
                    or not attr.is_contiguous() or not torch.equal(attr,guard)):
                raise ValueError("mixed CSR layout changed; reprepare circuit")

    def _select_mixed_rows(self,emitted_row):
        """Return canonical ascending original rows, logical branch, count.

        Same start/count expressions as the pinned original _active_group_rows.
        For low activity, reuse these exact temporaries and the total rather
        than recalculating them through a second call or copying CSR state.
        """
        graph=self._config.connectivity
        order,ptr=self._global_order,self._global_ptr
        active=emitted_row.nonzero(as_tuple=False).flatten()
        if active.numel()==0:return order[:0],"none",0
        starts=ptr.index_select(0,active)
        counts=ptr.index_select(0,active+1)-starts
        total=int(counts.sum().item())
        if total==0:return order[:0],"none",0
        if not 0<total<=graph.edge_count:
            raise ValueError("mixed active edge cardinality outside graph")
        if THRESHOLD_DENOMINATOR*total>=graph.edge_count:
            # Exact parent #554 canonical 1D compaction.
            mask=emitted_row.index_select(0,graph.pre_indices)
            rows=mask.nonzero(as_tuple=False).flatten()
            if rows.numel()!=total:
                raise ValueError("mixed mask cardinality differs from CSR")
            return rows,"mask",total
        # Original _active_group_rows exact expansion and sort after the
        # already performed starts/counts/total expressions.
        owners=torch.repeat_interleave(
            torch.arange(active.numel(),device=order.device,dtype=torch.int64),
            counts,output_size=total)
        offsets=torch.arange(total,device=order.device,dtype=torch.int64)-(counts.cumsum(0)-counts).index_select(0,owners)
        selected=order.index_select(0,starts.index_select(0,owners)+offsets)
        return torch.sort(selected).values,"csr",total

    def _project_fused_active(self,current,emitted,plasticity,step,pending_exc,pending_inh):
        if not self._fused_groups:return
        graph=self._config.connectivity
        batch,count=current.shape
        flat=current.new_zeros((batch,len(self._fused_groups)*count))
        for b,emitted_row in enumerate(emitted.unbind(0)):
            rows,_,_=self._select_mixed_rows(emitted_row)
            if rows.numel()==0:continue
            weights=graph.weights_nS if plasticity is None else plasticity.weights_nS[b]
            flat[b].index_add_(0,self._fused_index.index_select(0,rows),weights.index_select(0,rows))
        grouped=flat.view(batch,len(self._fused_groups),count)
        for group,(delay,inhibitory) in enumerate(self._fused_groups):
            target=pending_inh if inhibitory else pending_exc
            target[(step+delay)%pending_exc.shape[0]].add_(grouped[:,group,:])


class MixedActiveFixedCircuit(_MixedProjection,stable.StableMaskFixedCircuit):
    def __init__(self,config):
        verify_dependencies()
        super().__init__(config)


class MixedActiveLearningCircuit(_MixedProjection,stable.StableMaskLearningCircuit):
    def __init__(self,config):
        verify_dependencies()
        super().__init__(config)
