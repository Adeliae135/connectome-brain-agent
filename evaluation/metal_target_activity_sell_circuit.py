"""Opt-in exact emitted-source scatter of target/group presence bits on Metal."""
from __future__ import annotations

import torch
from evaluation.metal_split_palette_key_sell_circuit import (
    MetalSplitPaletteKeySellCircuit, split_palette_key_shader_source,
)

REPLACEMENTS=(
    ("device atomic_int* active, int n, int rings, int slots, int steps,",
     "device atomic_int* active, device atomic_uint* target_groups, int n, int rings, int slots, int steps,",1),
    ("atomic_load_explicit(active+emitted,memory_order_relaxed)!=0;",
     """atomic_load_explicit(active+emitted,memory_order_relaxed)!=0 &&
            ((atomic_load_explicit(target_groups+emitted*((n+3)/4)+i/4,memory_order_relaxed)
              >> uint(8*(i&3)+k))&1u)!=0;""",1),
    ("device atomic_int* active [[buffer(14)]],",
     """device atomic_int* active [[buffer(14)]],
    device atomic_uint* target_groups [[buffer(15)]],
    const device int* outgoing_ptr [[buffer(16)]],
    const device int* outgoing_key [[buffer(17)]],""",1),
    ("device atomic_int* active [[buffer(8)]],",
     """device atomic_int* active [[buffer(8)]],
    device atomic_uint* target_groups [[buffer(9)]],""",1),
    ("seed,active,n,rings,start,steps,t,i)",
     "seed,active,target_groups,n,rings,start,steps,t,i)",2),
    ("    if (emitted) atomic_store_explicit(active+t,1,memory_order_relaxed);",
     """    if (emitted) {
        atomic_store_explicit(active+t,1,memory_order_relaxed);
        int row=t*((n+3)/4);
        for (int j=outgoing_ptr[i]; j<outgoing_ptr[i+1]; ++j) {
            uint key=uint(outgoing_key[j]);
            int target=int(key>>3);
            uint bit=uint(8*(target&3))+(key&7u);
            atomic_fetch_or_explicit(target_groups+row+target/4,1u<<bit,memory_order_relaxed);
        }
    }""",1),
)


def target_activity_shader_source():
    source=split_palette_key_shader_source()
    for old,new,count in REPLACEMENTS:
        if source.count(old)!=count:
            raise RuntimeError("verified target activity shader anchor changed")
        source=source.replace(old,new)
    return source


def outgoing_target_groups(graph,delays,max_delay):
    n=graph.n_pre
    e=graph.edge_count
    if (type(max_delay) is not int or max_delay!=4 or graph.n_post!=n
            or not 1<=n<=65536 or not 1<=e<2**31):
        raise ValueError("target activity requires four delays and bounded square nonempty graph")
    source=graph.pre_indices.cpu().long()
    target=graph.post_indices.cpu().long()
    delay=torch.tensor(delays,dtype=torch.long)
    group=(max_delay-delay)*2+graph.is_inhibitory.cpu().long()
    if (delay.numel()!=e or not bool(((delay>=1)&(delay<=4)).all())
            or not bool(((source>=0)&(source<n)&(target>=0)&(target<n)&(group>=0)&(group<8)).all())):
        raise ValueError("outgoing target/group domain mismatch")
    order=torch.argsort(source,stable=True)
    ptr=torch.cat((torch.zeros(1,dtype=torch.int64),torch.bincount(source,minlength=n).cumsum(0)))
    keys=(target[order]<<3)|group[order]
    # Every original edge is retained once, in stable source-local order.
    if not torch.equal(keys>>3,target[order]) or not torch.equal(keys&7,group[order]):
        raise RuntimeError("outgoing key round-trip mismatch")
    if int(ptr[-1])!=e or not torch.equal(torch.repeat_interleave(torch.arange(n),ptr[1:]-ptr[:-1]),source[order]):
        raise RuntimeError("outgoing row round-trip mismatch")
    return tuple(x.to(graph.device,dtype=torch.int32).contiguous() for x in (ptr,keys))


class _TargetActivityDispatch:
    """Extend the existing chunk flag ABI; both flag buffers are private."""
    def __init__(self,wrapped,ptr,keys):
        self._step=wrapped._step
        self._pending=wrapped._pending
        self.ptr,self.keys=ptr,keys
        self.flags=self.target_groups=None

    def adex_step(self,*args,**kwargs):
        if self.flags is None or self.target_groups is None:
            raise RuntimeError("target activity flags not bound")
        return self._step(*args,self.flags,self.target_groups,self.ptr,self.keys,**kwargs)

    def pending_after(self,*args,**kwargs):
        if self.flags is None or self.target_groups is None:
            raise RuntimeError("target activity flags not bound")
        return self._pending(*args,self.flags,self.target_groups,**kwargs)


class MetalTargetActivitySellCircuit(MetalSplitPaletteKeySellCircuit):
    """Same stable gathering; only absent source/target groups may be skipped."""
    @staticmethod
    def _shader_source():
        return target_activity_shader_source()

    def __init__(self,config):
        super().__init__(config)
        p,k=outgoing_target_groups(self._config.connectivity,self._config.delay_steps,self._config.max_delay)
        self._library=_TargetActivityDispatch(self._library,p,k)
        self.last_target_groups=None

    def _run_tensor_chunk(self,current_pA,neural,syn,pending_exc,pending_inh,
                          plasticity,*,start,modulator,reward_active):
        if self._library.target_groups is not None:
            raise RuntimeError("concurrent target activity dispatch is unsupported")
        steps,batch,n=current_pA.shape
        words=(n+3)//4
        if batch!=1 or steps*words>=2**31 or steps*n*4>=2**31:
            raise ValueError("target activity batch one/int32 bounds")
        groups=torch.zeros((steps,words),dtype=torch.int32,device=current_pA.device)
        self._library.target_groups=groups
        self.last_target_groups=None
        try:
            result=super()._run_tensor_chunk(current_pA,neural,syn,pending_exc,pending_inh,
                plasticity,start=start,modulator=modulator,reward_active=reward_active)
            self.last_target_groups=groups
            return result
        finally:
            self._library.target_groups=None


@torch.no_grad()
def reference_target_activity(graph,delays,spikes,actual):
    """Check every raw word against original graph/emissions, including padding.

    Independent NumPy bitwise OR, never candidate outgoing CSR. Count examined
    original edges for within-chunk active target groups (pending excluded).
    """
    import numpy as np
    n=graph.n_post
    if spikes.dtype!=torch.bool or spikes.ndim!=3 or spikes.shape[1:]!=(1,n):
        raise ValueError("expected batch-one boolean spikes")
    steps=spikes.shape[0]
    if actual.dtype!=torch.int32 or actual.shape!=(steps,(n+3)//4):
        raise ValueError("target activity word shape mismatch")
    source=graph.pre_indices.cpu().numpy().astype(np.int64,copy=False)
    target=graph.post_indices.cpu().numpy().astype(np.int64,copy=False)
    group=(4-np.asarray(delays,dtype=np.int64))*2+graph.is_inhibitory.cpu().numpy().astype(np.int64,copy=False)
    target_word=target//4
    bit=np.left_shift(np.uint32(1),(8*(target%4)+group).astype(np.uint32))
    observed=actual.cpu().contiguous().numpy().view(np.uint32)
    emitted=spikes.cpu().numpy()[:,0,:]
    incoming=np.bincount(target*8+group,minlength=n*8).reshape(n,8)
    words=(n+3)//4
    target_idx=np.arange(n,dtype=np.int64)
    target_word_idx=target_idx//4
    shifts=(8*(target_idx%4)).astype(np.uint32)
    result=dict(words_checked=steps*words,active_target_group_steps=0,examined_edges=0,arriving_active_edges=0)
    for t in range(steps):
        active=emitted[t,source]
        expected=np.zeros(words,dtype=np.uint32)
        np.bitwise_or.at(expected,target_word[active],bit[active])
        if not np.array_equal(expected,observed[t]):
            raise AssertionError("target activity word mismatch")
        active_bytes=(expected[target_word_idx]>>shifts)&np.uint32(255)
        for k in range(8):
            if t+4-k//2>=steps:
                continue
            present=(active_bytes&(1<<k))!=0
            result["active_target_group_steps"]+=int(present.sum())
            result["examined_edges"]+=int(incoming[:,k][present].sum())
        result["arriving_active_edges"]+=int(np.count_nonzero(active & (t+4-group//2<steps)))
    if not 0<=result["arriving_active_edges"]<=result["examined_edges"]:
        raise AssertionError("target activity edge accounting mismatch")
    return result
