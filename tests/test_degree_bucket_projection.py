from types import SimpleNamespace
import pytest
import torch
from core.sparse_connectivity import SparseConnectivity
from core.degree_bucket_projection import build_buckets, project_buckets, MAX_BUCKETS
from evaluation.degree_bucket_benchmark import prepared, run
from evaluation.heterogeneous_learning_benchmark import condition, learning_workload
from evaluation.heterogeneous_learning_scaling import _ref
from evaluation.heterogeneous_realtime_profile import parity

def device_for(name):
    if name=="mps" and not torch.backends.mps.is_available():
        pytest.skip("actual MPS unavailable")
    return torch.device(name)

@pytest.mark.parametrize("name",["cpu","mps"])
def test_duplicate_variable_degree_learned_and_fixed(name):
    device=device_for(name)
    pre=torch.tensor([0,0,1,2,3,3,4],device=device)
    post=torch.tensor([1,1,1,0,2,0,0],device=device)
    w=torch.tensor([.25,.5,1.,2.,-0.,4.,8.],device=device)
    graph=SparseConnectivity(pre,post,w,torch.zeros(7,dtype=torch.bool,device=device),5,5)
    rows=torch.arange(7,device=device)
    buckets=build_buckets(graph,rows)
    assert sum(b.rows.numel() for b in buckets)==7
    emitted=torch.tensor([[True,False,True,False,True],[False,True,False,True,False]],device=device)
    current=torch.zeros((2,5),device=device)
    for plasticity in (None,SimpleNamespace(weights_nS=torch.stack((w,w*2)))):
        source=w if plasticity is None else plasticity.weights_nS
        increments=emitted.index_select(1,pre).to(w.dtype)*source
        want=current.new_zeros(current.shape)
        want.index_add_(1,post,increments)
        got=project_buckets(current,emitted,plasticity,buckets)
        assert torch.equal(got,want)
        assert torch.equal(torch.signbit(got),torch.signbit(want))
    assert torch.equal(project_buckets(current,emitted,None,()),current)

def test_many_degrees_fall_back():
    post=torch.tensor([i for i in range(MAX_BUCKETS+1) for _ in range(i+1)])
    n=post.numel()
    g=SparseConnectivity(torch.zeros(n,dtype=torch.int64),post,torch.ones(n),
                         torch.zeros(n,dtype=torch.bool),MAX_BUCKETS+1,MAX_BUCKETS+1)
    assert build_buckets(g,torch.arange(n)) is None

@pytest.mark.parametrize("name",["cpu","mps"])
@pytest.mark.parametrize("mode",["fixed","pair","reward","competitive"])
def test_full_multibatch_checkpoint(name,mode):
    device=device_for(name)
    base,drive,reward,budget=learning_workload(32,16,device)
    cfg,signal=condition(base,reward,budget,mode)
    drive=drive.repeat(1,2,1)
    if signal is not None: signal=torch.cat((signal,-signal),dim=1)
    reference=_ref(cfg)(drive,modulator=signal)
    for projection in ("dense","degree_bucket"):
        circuit,call=prepared(cfg,projection)
        check=parity(cfg,reference,call,drive,signal,8)
        assert check["spike_mismatches"]==0 and check["full_trace_and_final_checkpoint"]=="passed"
        assert check["restored_continuation"]=="passed"

def test_small_benchmark_reports_layout():
    r=run(torch.device("cpu"),sizes=(32,),modes=("fixed","competitive"),chunks=(8,),runs=1)
    assert len(r["rows"])==2
    for row in r["rows"]:
        assert row["layout"]["bucket_edges"]>0
        assert row["candidate_steps_s"]>0 and row["candidate_parity"]["spike_mismatches"]==0
