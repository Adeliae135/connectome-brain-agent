"""Native dynamic projection: ordered mapping, actual CUDA and checkpoint tests."""
from dataclasses import replace
import os
import pytest
import torch

from core.prepared_heterogeneous_circuit import PreparedLearningCircuit
from core.heterogeneous_adex_circuit import HeterogeneousCircuitState
from evaluation.heterogeneous_circuit_benchmark import _assert_sections
from evaluation.heterogeneous_learning_benchmark import learning_workload,condition
from evaluation.native_cuda_dynamic_projection import CUDA_SOURCE,projection_layout,NativeCudaProjectionLearningCircuit


@pytest.mark.parametrize("empty",[False,True])
def test_dynamic_projection_layout_canonical_edges(empty):
    cfg,_,_,_=learning_workload(37,4,torch.device("cpu"))
    g=cfg.connectivity
    delays=cfg.delay_steps
    if empty:
        g=replace(g,pre_indices=g.pre_indices[:0],post_indices=g.post_indices[:0],
            weights_nS=g.weights_nS[:0],is_inhibitory=g.is_inhibitory[:0])
        delays=()
    d=max(delays,default=1)
    p,degree,k,rows,present=projection_layout(g,delays,d)
    assert p.numel()==3 and degree.numel()==37
    group=[(v-1)*2+int(g.is_inhibitory[j]) for j,v in enumerate(delays)]
    assert present.tolist()==[i in group for i in range(2*d)]
    allrows=[]
    for i in range(37):
        expected=sorted([j for j in range(g.edge_count) if int(g.post_indices[j])==i],key=lambda j:group[j])
        actual=[]
        for rank in range(int(degree[i])):
            pos=int(p[i//32])+rank*32+i%32
            row=int(rows[pos]);packed=int(k[pos]);actual.append(row)
            assert packed>>20==group[row] and packed&1048575==int(g.pre_indices[row])
        assert actual==expected
        allrows+=actual
    assert sorted(allrows)==list(range(g.edge_count))


def test_dynamic_projection_source_and_cpu_rejection():
    assert "sum=sum+float(sp[b*s.n+source])*w" in CUDA_SOURCE
    assert "base+(end-1)*32+lane>=bound" in CUDA_SOURCE
    assert "row<0||row>=s.e" in CUDA_SOURCE
    cfg,_,R,budget=learning_workload(8,4,torch.device("cpu"))
    cfg,_=condition(cfg,R,budget,"pair")
    with pytest.raises(ValueError,match="actual FP32 CUDA"):
        NativeCudaProjectionLearningCircuit(cfg)


@pytest.fixture
def cuda():
    if os.environ.get("CONNECTOME_NATIVE_COMPILE_TESTS")!="1" or os.environ.get("CONNECTOME_NATIVE_TEST_DEVICE")!="cuda":
        pytest.skip("dedicated actual CUDA job required")
    if not torch.cuda.is_available():pytest.skip("actual CUDA unavailable")
    return torch.device("cuda")


@pytest.mark.parametrize("empty",[False,True])
def test_dynamic_projection_exact_emission_rings(cuda,empty):
    cfg,_,reward,budget=learning_workload(35,8,cuda)
    g=cfg.connectivity
    source=torch.tensor([] if empty else [0,1,5,9,1],device=cuda,dtype=torch.long)
    post=torch.tensor([] if empty else [0,32,32,34,0],device=cuda,dtype=torch.long)
    weights=torch.full((source.numel(),),.25,device=cuda)
    cfg=replace(cfg,connectivity=replace(g,pre_indices=source,post_indices=post,
        weights_nS=weights,is_inhibitory=(source%5==0)),delay_steps=() if empty else (1,1,2,3,3))
    cfg,_=condition(cfg,reward,budget,"pair")
    c=NativeCudaProjectionLearningCircuit(cfg,dynamics_mode="eager",learning_mode="eager")
    g=c._config.connectivity
    d=c._config.max_delay
    pe=torch.full((d,2,35),-0.,device=cuda);pi=pe.clone()
    pe[:,0,0]=.125;pi[:,1,-1]=.25
    a=pe.clone();b=pi.clone()
    for step in range(7):
        emitted=(torch.arange(35,device=cuda).unsqueeze(0)+step+torch.arange(2,device=cuda)[:,None])%2==0
        w=(torch.arange(2*g.edge_count,device=cuda,dtype=torch.float32).reshape(2,g.edge_count)+step)/16.
        valid=c._native_projection.native_emit_project(emitted.contiguous(),w,*c._native_layout,pe,pi,step%d)
        assert valid.all()
        for delay,inh,rows,pre,post,_ in c._groups:
            val=emitted.index_select(1,pre).float()*w.index_select(1,rows)
            out=torch.zeros((2,35),device=cuda).index_add_(1,post,val)
            (b if inh else a)[(step+delay)%d].add_(out)
        # Later modifications of the emission weights cannot alter in-flight sums.
        w.fill_(.875)
        for u,v in ((pe,a),(pi,b)):
            assert torch.equal(u,v)
            assert torch.equal(torch.signbit(u),torch.signbit(v))
    assert torch.equal(pe,a) and torch.equal(pi,b)


@pytest.mark.parametrize("mode",["pair","reward","competitive"])
def test_dynamic_projection_full_learning_and_restore(cuda,mode):
    cfg,drive,reward,budget=learning_workload(64,16,cuda)
    cfg,signal=condition(cfg,reward,budget,mode)
    ref=PreparedLearningCircuit(cfg)
    c=NativeCudaProjectionLearningCircuit(cfg,dynamics_mode="eager",learning_mode="eager")
    a=ref.simulate(drive,modulator=signal);b=c.simulate(drive,modulator=signal)
    assert torch.equal(a.spikes,b.spikes)
    for k in ("voltage_mV","adaptation_pA","excitatory_current_pA","inhibitory_current_pA"):
        torch.testing.assert_close(getattr(a,k),getattr(b,k),rtol=1e-4,atol=2e-3)
    _assert_sections(a.final_state.to_sections(cfg),b.final_state.to_sections(cfg),rtol=1e-4,atol=2e-3)
    first=c.simulate(drive[:7],modulator=None if signal is None else signal[:7])
    saved=HeterogeneousCircuitState.from_sections(first.final_state.to_sections(cfg),cfg,expected_logical_step=7)
    last=c.simulate(drive[7:],initial_state=saved,modulator=None if signal is None else signal[7:])
    assert torch.equal(torch.cat((first.spikes,last.spikes)),b.spikes)
    _assert_sections(b.final_state.to_sections(cfg),last.final_state.to_sections(cfg),rtol=1e-4,atol=2e-3)
    assert c.native_projection_calls==32
    previous=saved.to_sections(cfg)
    ids=c._native_layout[3];pos=int((ids>=0).nonzero()[0]);old=ids[pos].clone()
    ids[pos]=-1
    try:
        with pytest.raises(ValueError,match="chunk rejected"):
            c.simulate(drive[7:8],initial_state=saved,modulator=None if signal is None else signal[7:8])
        _assert_sections(previous,saved.to_sections(cfg),rtol=0,atol=0)
    finally:
        ids[pos]=old
