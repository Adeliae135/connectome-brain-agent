"""CPU reference tests for graph replay prerequisites; no fake CUDA success."""
import pytest
import torch
from evaluation.cuda_graph_learning_probe import (
    MODES, STEPS, signal_plan, scenario, validate_operands, make_chunk, GraphChunk, check_chunk,
)
from core.compiled_plasticity import unpack
from evaluation.heterogeneous_learning_benchmark import learning_workload, condition


@pytest.mark.parametrize("mode",MODES)
def test_eager_chunk_and_changed_input_continuation(mode):
    base,_,reward,budget=learning_workload(32,STEPS,torch.device("cpu"))
    cfg,_=condition(base,reward,budget,mode)
    learner=cfg.learner()
    initial=unpack(learner.initial_state(2))
    original=tuple(x.clone() for x in initial)
    assert STEPS%learner.max_delay==0
    em1,r1=scenario(learner,mode,8,phase=0,batch=2)
    em2,r2=scenario(learner,mode,8,phase=1,batch=2)
    plan=signal_plan(mode)
    validate_operands(initial,em1,r1,(initial,em1,r1),plan)
    chunk=make_chunk(learner,mode,cfg.dt_ms)
    first=chunk(initial,em1,r1)
    p1=check_chunk(learner,mode,cfg.dt_ms,initial,em1,r1,first)
    prior=first[-1][:5]
    second=chunk(prior,em2,r2)
    p2=check_chunk(learner,mode,cfg.dt_ms,prior,em2,r2,second,start=STEPS)
    assert p1["passed"] and p2["passed"] and not torch.equal(em1,em2)
    assert all(torch.equal(a,b) for a,b in zip(initial,original,strict=True))
    bad=list(first)
    wrong=list(bad[0]); wrong[-2]=torch.tensor(False); bad[0]=tuple(wrong)
    assert not check_chunk(learner,mode,cfg.dt_ms,initial,em1,r1,bad)["passed"]
    with pytest.raises(ValueError,match="shape/device/dtype"):
        validate_operands(initial,em1[:1],r1,(initial,em1,r1),plan)
    invalid=r1.clone(); invalid[0,0]=1.
    with pytest.raises(ValueError,match="reward differs"):
        validate_operands(initial,em1,invalid,(initial,em1,r1),plan)
    with pytest.raises(RuntimeError,match="actual CUDA"):
        GraphChunk(chunk,initial,em1,r1,plan)
