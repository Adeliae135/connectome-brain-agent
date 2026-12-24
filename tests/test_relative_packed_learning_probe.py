import pytest
import torch
from dataclasses import replace

from core.compiled_plasticity import unpack
from evaluation import relative_packed_learning_probe as p
from evaluation.packed_learning_state_probe import PackedLayout,packed_kernel,check,exact
from evaluation.compiled_plasticity_probe import inputs
from evaluation.heterogeneous_learning_benchmark import learning_workload,condition


def test_relative_block_bounds_and_exact_padding():
    good=torch.cat((torch.arange(64,dtype=torch.int32),torch.tensor([10000,10255],dtype=torch.int32)))
    r=p.RelativeIndex(good)
    assert r.offsets.dtype==torch.uint8 and r.bases.dtype==torch.int32
    assert torch.equal(r.decode(),good)
    assert r.bytes()==2*(64+4)
    for bad in ([0,256],[1,1],[2,1],[-1,0]):
        with pytest.raises(ValueError):
            p.RelativeIndex(torch.tensor(bad,dtype=torch.int32))
    empty=p.RelativeIndex(torch.empty(0,dtype=torch.int32))
    assert empty.decode().numel()==0 and empty.bytes()==0


@pytest.mark.parametrize("name",["cpu","mps"])
@pytest.mark.parametrize("polarity",["mixed","all_exc","all_inh","empty"])
def test_relative_native_multibatch(name,polarity):
    if name=="mps" and not torch.backends.mps.is_available():
        pytest.skip("actual MPS unavailable")
    device=torch.device(name)
    base,_,reward,budget=learning_workload(16,16,device)
    g=base.connectivity
    if polarity=="empty":
        g=replace(g,pre_indices=g.pre_indices[:0],post_indices=g.post_indices[:0],
                  weights_nS=g.weights_nS[:0],is_inhibitory=g.is_inhibitory[:0])
        base=replace(base,connectivity=g,delay_steps=())
    elif polarity in ("all_exc","all_inh"):
        base=replace(base,connectivity=replace(g,is_inhibitory=torch.full_like(g.is_inhibitory,polarity=="all_inh")))
    cfg,_=condition(base,reward,budget,"reward")
    learner=cfg.learner()
    initial=unpack(learner.initial_state(2))
    index=PackedLayout(learner)
    relative=p.RelativePackedLayout(learner)
    assert relative.exc is None and torch.equal(relative.resolve_exc(),index.exc)
    assert all(exact(a,b) for a,b in zip(initial,relative.expand(relative.compress(initial)),strict=True))
    native=p.native_validated(learner,"reward_active",cfg.dt_ms)
    result=check(learner,"reward_active",cfg.dt_ms,native,packed_kernel(learner,"reward_active",cfg.dt_ms,relative),relative,initial,tuple(inputs(learner,"reward_active",8,batch=2)))
    assert result["passed"] and result["native_boundary_roundtrip"]=="passed"


def test_small_eager_matched_and_bound():
    with pytest.raises(ValueError,match="native comparison"):
        p.run(torch.device("cpu"),sizes=(262144,),compile_probe=False)
    r=p.run(torch.device("cpu"),sizes=(128,),modes=("competitive_active",),runs=1,compile_probe=False)
    assert len(r["rows"])==2
    for x in r["rows"]:
        a,b=x["layout"]["index"],x["layout"]["relative"]
        assert a["packed_state_bytes"]==b["packed_state_bytes"]
        assert b["extra_static_index_bytes"]<a["extra_static_index_bytes"]
        assert x["eager"]["relative"]["parity"]["passed"]
        assert x["compiled_status"]=="not_requested"
