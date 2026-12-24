import pytest
import torch

from core.compiled_plasticity import make_kernel,unpack,pack
from evaluation import packed_learning_state_probe as p
from evaluation.compiled_plasticity_probe import inputs
from evaluation.heterogeneous_learning_benchmark import learning_workload,condition


@pytest.mark.parametrize("name",["cpu","mps"])
@pytest.mark.parametrize("mode",p.MODES)
def test_packed_multibatch(name,mode):
    if name=="mps" and not torch.backends.mps.is_available():
        pytest.skip("actual MPS unavailable")
    device=torch.device(name)
    base,_,signal,budget=learning_workload(16,16,device)
    cfg,_=condition(base,signal,budget,mode.split("_")[0])
    learner=cfg.learner()
    initial=unpack(learner.initial_state(2))
    layout=p.PackedLayout(learner)
    assert layout.exc.dtype==torch.int32
    compressed=layout.compress(initial)
    assert all(p.exact(a,b) for a,b in zip(initial,layout.expand(compressed),strict=True))
    native=make_kernel(learner,mode,cfg.dt_ms)
    candidate=p.packed_kernel(learner,mode,cfg.dt_ms,layout)
    result=p.check(learner,mode,cfg.dt_ms,native,candidate,layout,initial,tuple(inputs(learner,mode,8,batch=2)))
    assert result["passed"] and result["native_boundary_roundtrip"]=="passed"


def test_inconsistent_arrival_and_inhibited_signed_zero_reject():
    base,_,signal,budget=learning_workload(16,16,torch.device("cpu"))
    cfg,_=condition(base,signal,budget,"competitive")
    learner=cfg.learner()
    values=unpack(learner.initial_state(1))
    layout=p.PackedLayout(learner)
    seen=set()
    duplicate=None
    for i,k in enumerate(layout.key().tolist()):
        if k in seen:
            duplicate=i
            break
        seen.add(k)
    assert duplicate is not None
    a=values[0].clone()
    a[0,duplicate]=1.
    with pytest.raises(ValueError,match="factorable"):
        layout.compress((a,*values[1:]))
    e=values[-1].clone()
    e[:,learner.graph.is_inhibitory]=-0.
    learner.validate(pack((*values[:4],e),"competitive_active"),1,0)
    with pytest.raises(ValueError,match="positive zero"):
        layout.compress((*values[:4],e))


def test_probe_native_guard_and_small_result():
    with pytest.raises(ValueError,match="native bounded"):
        p.run(torch.device("cpu"),sizes=(262144,))
    r=p.run(torch.device("cpu"),sizes=(128,),modes=("competitive_active",),runs=1)
    assert len(r["rows"])==2
    for row in r["rows"]:
        s=row["layout"]
        assert s["packed_state_elements"]<s["native_state_elements"]
        assert s["packed_plus_extra_indices_bytes"]==s["packed_state_bytes"]+s["extra_static_index_bytes"]
        assert row["parity"]["native_boundary_roundtrip"]=="passed"
        assert s["shared_native_delay_index_bytes"]>0
