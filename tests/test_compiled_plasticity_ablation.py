"""Check separated math and flattened arrival gather against existing learner."""
import pytest
import torch
from evaluation.compiled_plasticity_ablation import flat_sequence, make_math, split_call
from evaluation.compiled_plasticity_probe import MODES, unpack, inputs, trajectory
from evaluation.heterogeneous_learning_benchmark import learning_workload, condition


@pytest.mark.parametrize("mode",MODES)
@pytest.mark.parametrize("batch",[1,2])
def test_split_paths_match_independent_arrival_history(mode,batch):
    base,_,reward,budget=learning_workload(32,16,torch.device("cpu"))
    cfg,_=condition(base,reward,budget,mode.split("_")[0])
    learner=cfg.learner()
    initial=unpack(learner.initial_state(batch))
    seq=tuple(inputs(learner,mode,8,batch=batch))
    numeric=make_math(learner,mode,cfg.dt_ms)
    for flat in (False,True):
        call=split_call(learner,numeric,flat=flat)
        steps=flat_sequence(learner,seq) if flat else seq
        check=trajectory(learner,mode,cfg.dt_ms,call,initial,steps)
        assert check["passed"]
    assert not initial[3].any()
    # Distinct nonzero history across batches verifies flattened indices map
    # exactly to the selected ring slot and presynaptic neuron.
    history=torch.arange(learner.max_delay*batch*learner.graph.n_pre).reshape(
        learner.max_delay,batch,learner.graph.n_pre)%7==0
    pre=learner.graph.pre_indices
    for a,b in zip(seq,flat_sequence(learner,seq),strict=True):
        old=history.permute(1,0,2)
        assert torch.equal(old[:,a[1],pre],old.reshape(batch,-1).index_select(1,b[1]))
