import pytest
import torch
from dataclasses import replace

from core.prepared_heterogeneous_circuit import PreparedFixedCircuit,PreparedLearningCircuit
from evaluation.aggregate_static_guard_probe import AggregatedGuardFixedCircuit,NativeGuardFixedCircuit,run
from evaluation.heterogeneous_learning_benchmark import learning_workload,condition


@pytest.mark.parametrize("name",["cpu","mps"])
@pytest.mark.parametrize("fault",["pre","post","weight","nan","zero_sign","polarity","shape","config"])
def test_same_rejection(name,fault):
    if name=="mps" and not torch.backends.mps.is_available():
        pytest.skip("actual MPS unavailable")
    base,_,reward,budget=learning_workload(32,16,torch.device(name))
    cfg,_=condition(base,reward,budget,"fixed")
    if fault=="zero_sign":
        w=cfg.connectivity.weights_nS.clone();w[0]=0.
        cfg=replace(cfg,connectivity=replace(cfg.connectivity,weights_nS=w))
    for cls in (NativeGuardFixedCircuit,PreparedFixedCircuit,AggregatedGuardFixedCircuit):
        c=cls(cfg)
        c._check_static_graph()
        g=c._config.connectivity
        if fault=="pre": g.pre_indices[0]=(g.pre_indices[0]+1)%g.n_pre
        elif fault=="post": g.post_indices[0]=(g.post_indices[0]+1)%g.n_post
        elif fault=="weight": g.weights_nS[0]+=1
        elif fault=="nan": g.weights_nS[0]=float("nan")
        elif fault=="zero_sign": g.weights_nS[0]=-0.
        elif fault=="polarity": g.is_inhibitory[0]=~g.is_inhibitory[0]
        elif fault=="shape": object.__setattr__(g,"pre_indices",g.pre_indices[:1])
        else: c._config=replace(c._config)
        with pytest.raises(ValueError,match="prepared static"):
            c._check_static_graph()


def test_small_reference_and_guard_profile():
    r=run(torch.device("cpu"),sizes=(128,),chunks=(8,),activities=("stress",),runs=2)
    assert len(r["rows"])==1
    x=r["rows"][0]
    assert x["parity"]["native"]["spike_mismatches"]==x["parity"]["aggregate"]["spike_mismatches"]==0
    assert x["parity"]["aggregate"]["restored_continuation"]=="passed"
    assert x["timing"]["aggregate"]["steps_s"]>0
    a,b=x["guard_profile"]["native"],x["guard_profile"]["aggregate"]
    if all(y["host_operator_status"]=="measured_host_only" for y in (a,b)):
        assert a["aten_equal"]>=5 and b["aten_equal"]>=5

@pytest.mark.parametrize("name",["cpu","mps"])
def test_real_dispatch_only_fixed_eager_dense_mps(name):
    if name=="mps" and not torch.backends.mps.is_available():
        pytest.skip("actual MPS unavailable")
    base,_,signal,budget=learning_workload(16,16,torch.device(name))
    fixed,_=condition(base,signal,budget,"fixed")
    learning,_=condition(base,signal,budget,"competitive")
    assert PreparedFixedCircuit(fixed)._use_aggregate_static_graph_guard()==(name=="mps")
    assert not PreparedFixedCircuit(fixed,projection_mode="active_csr")._use_aggregate_static_graph_guard()
    assert not PreparedLearningCircuit(learning)._use_aggregate_static_graph_guard()
    assert not NativeGuardFixedCircuit(fixed)._use_aggregate_static_graph_guard()
    assert AggregatedGuardFixedCircuit(fixed)._use_aggregate_static_graph_guard()
