"""CPU-only parity/negative tests for compact graph output prerequisites."""
import pytest
import torch
from core.compiled_plasticity import unpack
from evaluation.cuda_graph_learning_probe import MODES,STEPS,make_chunk,scenario,check_chunk
from evaluation.cuda_graph_compact_learning_probe import numerical_summary,check_summary,check_compact,snapshot_bytes,run
from evaluation.heterogeneous_learning_benchmark import learning_workload,condition


@pytest.mark.parametrize("mode",MODES)
def test_compact_trace_parity_and_invalid_flags(mode):
    base,_,reward,budget=learning_workload(32,STEPS,torch.device("cpu"))
    cfg,_=condition(base,reward,budget,mode)
    learner=cfg.learner()
    initial=unpack(learner.initial_state(2))
    summarize=lambda row:numerical_summary(learner,row)
    full=make_chunk(learner,mode,cfg.dt_ms,summarize=summarize)
    compact=make_chunk(learner,mode,cfg.dt_ms,summarize=summarize,retain_intermediates=False)
    prior=initial
    for i in range(2):
        em,r=scenario(learner,mode,8,phase=i,batch=2)
        a=full(prior,em,r)
        b=compact(prior,em,r)
        assert check_chunk(learner,mode,cfg.dt_ms,prior,em,r,a[:-1],start=i*STEPS)["passed"]
        assert check_compact(learner,mode,prior,a,b,2,(i+1)*STEPS)["passed"]
        assert snapshot_bytes(b)<snapshot_bytes(a)
        # Invalid middle-step flag must be rejected even with identical final state.
        bad=b[-1][0].clone(); bad[3,1]=False
        with pytest.raises(ValueError,match="invalid intermediate"):
            check_compact(learner,mode,prior,a,(b[0],(bad,)),2,(i+1)*STEPS)
        row=list(a[3])
        row[6]=torch.tensor(False)
        assert not summarize(tuple(row))[0]
        row=list(a[3]); row[0]=row[0].clone(); row[0][0,0]=float("inf")
        assert not summarize(tuple(row))[3]
        row=list(a[3]); row[2]=row[2].clone(); row[2][0,0]=float("nan")
        assert not summarize(tuple(row))[4]
        if mode!="pair":
            row=list(a[3]); row[4]=row[4].clone(); row[4][0,0]=float("inf")
            assert not summarize(tuple(row))[5]
        if mode=="competitive":
            row=list(a[3]); row[2]=torch.full_like(row[2],1e9)
            assert not summarize(tuple(row))[6]
        prior=tuple(x.clone() for x in b[0])


def test_compact_probe_requires_cuda_and_summary():
    with pytest.raises(RuntimeError,match="actual CUDA"):
        run(torch.device("cpu"))
    base,_,reward,budget=learning_workload(32,STEPS,torch.device("cpu"))
    cfg,_=condition(base,reward,budget,"pair")
    with pytest.raises(ValueError,match="compact output requires"):
        make_chunk(cfg.learner(),"pair",cfg.dt_ms,retain_intermediates=False)
    with pytest.raises(ValueError,match="ordered"):
        check_summary(torch.ones((STEPS,6),dtype=torch.bool))
