import pytest
import torch
from unittest.mock import patch

from evaluation import sharded_packed_learning_scale as s
from evaluation.relative_packed_learning_probe import RelativePackedLayout
from evaluation.heterogeneous_learning_benchmark import learning_workload,condition


@pytest.mark.parametrize("name",["cpu","mps"])
def test_small_direct_and_sharded_reference(name):
    if name=="mps" and not torch.backends.mps.is_available():
        pytest.skip("actual MPS unavailable")
    with patch.object(s,"preflight",return_value={"status":"ready"}):
        r=s.run(torch.device(name),size=128,runs=1)
    assert r["status"]=="measured" and r["monolithic_native_allowed"]
    assert len(r["reference_shards"])==2
    assert sum(x["edges"] for x in r["reference_shards"])==r["edges"]
    assert all(x["native_elements"]<=r["native_element_limit"] for x in r["reference_shards"])
    for row in r["rows"]:
        p=row["parity"]
        assert p["passed"] and p["sharded_native_tensor_roundtrip"]=="passed"
        assert p["direct_native_reference"]=="passed"
        assert row["timing"]["isolated_steps_per_second"]>0


def test_scale_count_limits_and_no_allocation_when_preflight_fails():
    n=262144
    assert s.native_elements(n,16*n,4)==13893632>s.MAX_PLASTICITY_ELEMENTS
    assert s.packed_elements(n,16*n,3357000,4)<s.MAX_PLASTICITY_ELEMENTS
    with patch.object(s,"preflight",return_value={"status":"insufficient_planning_headroom"}),patch.object(s,"learning_workload") as work:
        r=s.run(torch.device("cpu"),size=n)
    assert r["status"]=="insufficient_planning_headroom" and not r["rows"]
    work.assert_not_called()


def test_packed_future_history_and_shard_disagreement_reject():
    base,_,signal,budget=learning_workload(16,16,torch.device("cpu"))
    cfg,_=condition(base,signal,budget,"competitive")
    learner=cfg.learner()
    layout=RelativePackedLayout(learner)
    values=s.make_packed_initial(learner,layout)
    h=values[3].clone()
    h[0,0,0]=True
    with pytest.raises(ValueError,match="future"):
        s.validate_packed(learner,layout,(*values[:3],h,values[4]),0)
    shards,_=s.make_shards(learner,layout,budget)
    raw=[s.extract_native(values,shard) for shard in shards]
    p=raw[1][1].clone()
    p[0,0]=1.
    raw[1]=(raw[1][0],p,*raw[1][2:])
    with pytest.raises(ValueError,match="disagreement"):
        s.restore_shards(learner,layout,shards,raw,0)
