"""Static eligibility contraction must preserve native checkpoint and flags."""
from dataclasses import replace
import pytest
import torch
from core.compiled_plasticity import unpack, make_kernel
from core.delayed_three_factor_stdp import DelayedThreeFactorSTDP
from core.sparse_connectivity import SparseConnectivity
from evaluation.compiled_plasticity_probe import inputs
from evaluation.compact_eligibility_probe import MODES, EligibilityLayout,make_compact_kernel,check_trajectory
from evaluation.heterogeneous_learning_benchmark import REWARD,learning_workload,condition


@pytest.mark.parametrize("mode",MODES)
@pytest.mark.parametrize("period",[256,8])
def test_compact_trajectory_batch_two(mode,period):
    base,_,rewards,budget=learning_workload(32,16,torch.device("cpu"))
    cfg,_=condition(base,rewards,budget,mode.split("_")[0])
    learner=cfg.learner()
    layout=EligibilityLayout(learner)
    initial=unpack(learner.initial_state(2))
    assert all(torch.equal(a,b) for a,b in zip(initial,layout.expand(layout.compress(initial)),strict=True))
    result=check_trajectory(learner,mode,cfg.dt_ms,make_compact_kernel(learner,mode,cfg.dt_ms,layout),
                            layout,initial,tuple(inputs(learner,mode,period,batch=2)))
    assert result["passed"] and result["exact_signed_bits"]
    bad=list(initial)
    bad[4]=bad[4].clone()
    if layout.inh.numel():
        bad[4][0,layout.inh[0]]=-0.
        learner.validate(replace(learner.initial_state(2),eligibility=bad[4]),2,0)
        with pytest.raises(ValueError,match="positive zero"):
            layout.compress(bad)


@pytest.mark.parametrize("polarity",["all_exc","all_inh","empty","mixed"])
def test_inhibitory_zero_overflow_and_empty_graph(polarity):
    pre=[] if polarity=="empty" else [0,1,0,1]
    post=[] if polarity=="empty" else [1,0,0,1]
    flags={"all_exc":[False]*4,"all_inh":[True]*4,"empty":[],"mixed":[False,True,False,True]}[polarity]
    graph=SparseConnectivity(torch.tensor(pre,dtype=torch.long),torch.tensor(post,dtype=torch.long),
        torch.full((len(pre),),.1),torch.tensor(flags,dtype=torch.bool),2,2)
    learner=DelayedThreeFactorSTDP(graph,(1,)*len(pre),replace(REWARD,learning_rate=1e20))
    initial=unpack(learner.initial_state(2))
    layout=EligibilityLayout(learner)
    spikes,slots,write,_=next(inputs(learner,"reward_active",8,batch=2))
    mod=torch.full((2,),1e20)
    native=make_kernel(learner,"reward_active",.2)(spikes,*initial,slots,write,mod)
    compact=make_compact_kernel(learner,"reward_active",.2,layout)(spikes,*layout.compress(initial),slots,write,mod)
    assert torch.equal(native[-2],compact[-2])
    assert bool(compact[-2])==(polarity=="empty")
    # Zero reward branch must not compute an overflow-prone weight change.
    a=make_kernel(learner,"reward_zero",.2)(spikes,*initial,slots,write,torch.zeros(2))
    b=make_compact_kernel(learner,"reward_zero",.2,layout)(spikes,*layout.compress(initial),slots,write,torch.zeros(2))
    assert all(torch.equal(x,y) for x,y in zip(a,(*layout.expand(b[:5]),*b[5:]),strict=True))
