from dataclasses import replace
import pytest
import torch

from core.compiled_plasticity import make_kernel,unpack,pack
from evaluation import masked_packed_learning_probe as p
from evaluation.packed_learning_state_probe import PackedLayout,packed_kernel,check,exact
from evaluation.compiled_plasticity_probe import inputs
from evaluation.heterogeneous_learning_benchmark import learning_workload,condition


@pytest.mark.parametrize("name",["cpu","mps"])
@pytest.mark.parametrize("polarity",["mixed","all_exc","all_inh","empty"])
def test_stable_mask_roundtrip_and_native_parity(name,polarity):
    if name=="mps" and not torch.backends.mps.is_available():
        pytest.skip("actual MPS unavailable")
    device=torch.device(name)
    base,_,signal,budget=learning_workload(16,16,device)
    g=base.connectivity
    if polarity=="empty":
        g=replace(g,pre_indices=g.pre_indices[:0],post_indices=g.post_indices[:0],
                  weights_nS=g.weights_nS[:0],is_inhibitory=g.is_inhibitory[:0])
        base=replace(base,connectivity=g,delay_steps=())
    elif polarity in ("all_exc","all_inh"):
        base=replace(base,connectivity=replace(g,is_inhibitory=torch.full_like(g.is_inhibitory,polarity=="all_inh")))
    cfg,_=condition(base,signal,budget,"reward")
    learner=cfg.learner()
    initial=unpack(learner.initial_state(2))
    # Explicit distinct values verify batch/edge order.
    w=initial[2]
    native_values=torch.arange(w.numel(),device=device,dtype=w.dtype).reshape(w.shape)
    index=PackedLayout(learner,index_mode="index")
    mask=PackedLayout(learner,index_mode="mask")
    assert mask.exc is None
    assert exact(mask.select_exc(native_values),index.select_exc(native_values))
    assert exact(mask.write_exc(w,mask.select_exc(native_values)),index.write_exc(w,index.select_exc(native_values)))
    assert all(exact(a,b) for a,b in zip(initial,mask.expand(mask.compress(initial)),strict=True))
    native=make_kernel(learner,"reward_active",cfg.dt_ms)
    kernel=packed_kernel(learner,"reward_active",cfg.dt_ms,mask)
    result=check(learner,"reward_active",cfg.dt_ms,native,kernel,mask,initial,tuple(inputs(learner,"reward_active",8,batch=2)))
    assert result["passed"] and result["native_boundary_roundtrip"]=="passed"


def test_mask_negative_zero_and_nonfactorable_reject():
    base,_,signal,budget=learning_workload(16,16,torch.device("cpu"))
    cfg,_=condition(base,signal,budget,"reward")
    l=cfg.learner()
    values=unpack(l.initial_state(1))
    mask=PackedLayout(l,index_mode="mask")
    e=values[-1].clone()
    e[:,l.graph.is_inhibitory]=-0.
    l.validate(pack((*values[:4],e),"reward_active"),1,0)
    with pytest.raises(ValueError,match="positive zero"):
        mask.compress((*values[:4],e))
    a=values[0].clone()
    keys=mask.key().tolist()
    seen=set()
    for i,k in enumerate(keys):
        if k in seen:
            a[0,i]=1.
            break
        seen.add(k)
    with pytest.raises(ValueError,match="factorable"):
        mask.compress((a,*values[1:4],e))


def test_small_matched_probe_and_storage():
    r=p.run(torch.device("cpu"),sizes=(128,),modes=("competitive_active",),runs=1)
    assert len(r["rows"])==2
    for row in r["rows"]:
        a,b=row["variants"]["index"],row["variants"]["mask"]
        assert a["layout"]["packed_state_bytes"]==b["layout"]["packed_state_bytes"]
        assert a["layout"]["extra_static_index_bytes"]-b["layout"]["extra_static_index_bytes"]==4*b["layout"]["excitatory_edges"]
        assert a["parity"]["native_boundary_roundtrip"]==b["parity"]["native_boundary_roundtrip"]=="passed"
