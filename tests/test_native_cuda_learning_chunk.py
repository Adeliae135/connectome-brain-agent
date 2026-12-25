"""Native complete learning chunk: threshold, full reference and restore gates."""
from dataclasses import replace
import os
import pytest
import torch

from core.adaptive_dynamics import AdExState,ConductanceState
from core.prepared_heterogeneous_circuit import PreparedLearningCircuit
from core.heterogeneous_adex_circuit import HeterogeneousCircuitState
from evaluation.heterogeneous_circuit_benchmark import _assert_sections
from evaluation.heterogeneous_learning_benchmark import learning_workload,condition
from evaluation.metal_incoming_benchmark import threshold_inputs
from evaluation.native_cuda_learning_chunk import CUDA_SOURCE,budget_layout,NativeCudaChunkLearningCircuit,native_neural_math,inactive_projection_source


def test_native_chunk_source_and_cpu_rejection():
    assert native_neural_math() in CUDA_SOURCE
    active=inactive_projection_source(CUDA_SOURCE)
    assert "if(sp[b*s.n+source])sum=sum+weights[b*s.e+row];" in active
    assert "row<0||row>=s.e" in active and "valid[j]=valid[j]&&ok;" in active
    assert "ok[id]=ok[id]&&valid&&rank==end;" in CUDA_SOURCE
    assert "valid[j]=valid[j]&&ok;" in CUDA_SOURCE
    assert "isfinite(change)" in CUDA_SOURCE
    assert "result-c.budget<=c.tolerance" in CUDA_SOURCE
    assert CUDA_SOURCE.index("integrate_step<<<")<CUDA_SOURCE.index("emit_project<<<")<CUDA_SOURCE.index("update_edge<<<")<CUDA_SOURCE.index("advance_post_history<<<")<CUDA_SOURCE.index("apply_budget<<<")
    cfg,_,r,b=learning_workload(8,4,torch.device("cpu"))
    cfg,_=condition(cfg,r,b,"pair")
    with pytest.raises(ValueError,match="actual FP32 CUDA"):NativeCudaChunkLearningCircuit(cfg)


def test_budget_layout_stable_canonical_order():
    cfg,_,_,_=learning_workload(37,4,torch.device("cpu"))
    g=cfg.connectivity;p,rows=budget_layout(g)
    assert p.numel()==38 and int(p[-1])==g.edge_count
    for i in range(37):
        assert rows[int(p[i]):int(p[i+1])].long().tolist()==(g.post_indices==i).nonzero().flatten().tolist()
    assert sorted(rows.tolist())==list(range(g.edge_count))


@pytest.fixture
def cuda():
    if os.environ.get("CONNECTOME_NATIVE_COMPILE_TESTS")!="1" or os.environ.get("CONNECTOME_NATIVE_TEST_DEVICE")!="cuda":
        pytest.skip("dedicated actual CUDA job required")
    if not torch.cuda.is_available():pytest.skip("actual CUDA unavailable")
    return torch.device("cuda")


def compare(cfg,a,b):
    assert torch.equal(a.spikes,b.spikes)
    for k in ("voltage_mV","adaptation_pA","excitatory_current_pA","inhibitory_current_pA"):
        torch.testing.assert_close(getattr(a,k),getattr(b,k),rtol=1e-4,atol=2e-3)
    _assert_sections(a.final_state.to_sections(cfg),b.final_state.to_sections(cfg),rtol=1e-4,atol=2e-3)


@pytest.mark.parametrize("mode,empty",[("pair",False),("reward",False),("competitive",False),("pair",True),("reward",True),("competitive",True)])
@pytest.mark.parametrize("skip",[False,True])
def test_native_chunk_full_learning_and_restore(cuda,mode,empty,skip):
    cfg,drive,reward,budget=learning_workload(65,16,cuda)
    if empty:
        g=cfg.connectivity
        cfg=replace(cfg,connectivity=replace(g,pre_indices=g.pre_indices[:0],post_indices=g.post_indices[:0],
            weights_nS=g.weights_nS[:0],is_inhibitory=g.is_inhibitory[:0]),delay_steps=())
    cfg,signal=condition(cfg,reward,budget,mode)
    ref=PreparedLearningCircuit(cfg)
    c=NativeCudaChunkLearningCircuit(cfg,skip_inactive_projection=skip)
    a=ref.simulate(drive,modulator=signal);b=c.simulate(drive,modulator=signal)
    compare(cfg,a,b)
    assert c.last_native_host_calls==1 and c.last_native_dispatches==16*(3+int(not empty))+(int((signal!=0).sum()) if mode=="competitive" else 0)
    first=c.simulate(drive[:7],modulator=None if signal is None else signal[:7])
    saved=HeterogeneousCircuitState.from_sections(first.final_state.to_sections(cfg),cfg,expected_logical_step=7)
    last=c.simulate(drive[7:],initial_state=saved,modulator=None if signal is None else signal[7:])
    assert torch.equal(torch.cat((first.spikes,last.spikes)),b.spikes)
    for k in ("voltage_mV","adaptation_pA","excitatory_current_pA","inhibitory_current_pA"):
        torch.testing.assert_close(torch.cat((getattr(first,k),getattr(last,k))),getattr(b,k),rtol=1e-4,atol=2e-3)
    _assert_sections(b.final_state.to_sections(cfg),last.final_state.to_sections(cfg),rtol=1e-4,atol=2e-3)
    assert c.native_chunk_calls==3 and c.native_steps==32
    if not empty:
        previous=saved.to_sections(cfg)
        ids=c._native_layout[3];pos=int((ids>=0).nonzero()[0]);old=ids[pos].clone()
        ids[pos]=-1
        try:
            with pytest.raises(ValueError,match="chunk rejected"):
                c.simulate(drive[7:8],initial_state=saved,modulator=None if signal is None else signal[7:8])
            _assert_sections(previous,saved.to_sections(cfg),rtol=0,atol=0)
        finally:ids[pos]=old


@pytest.mark.parametrize("mode",["pair","reward","competitive"])
@pytest.mark.parametrize("skip",[False,True])
def test_native_chunk_threshold(cuda,mode,skip):
    cfg,_,reward,budget=learning_workload(128,8,cuda)
    cfg,_=condition(cfg,reward,budget,mode)
    ref=PreparedLearningCircuit(cfg)
    native=NativeCudaChunkLearningCircuit(cfg,skip_inactive_projection=skip)
    graph=cfg.connectivity
    model=ref._model.initial_state(1,device=graph.device,dtype=graph.dtype)
    current,v,w,ge,gi,exc,inh=threshold_inputs(ref._parameters,(model.voltage_mV,model.adaptation_pA),cfg)
    zero=current.new_zeros(cfg.pending_shape(1))
    start=HeterogeneousCircuitState(ref._capture_neuron(AdExState(v,w),0),
        ConductanceState(ge,gi),zero,zero.clone(),ref.config_fingerprint,ref._learner.initial_state(1))
    mod=None if mode=="pair" else current.new_zeros((1,1))
    a=ref.simulate(current.view(1,1,-1),initial_state=start,modulator=mod)
    b=native.simulate(current.view(1,1,-1),initial_state=start,modulator=mod)
    compare(cfg,a,b)


@pytest.mark.parametrize("skip",[False,True])
def test_native_chunk_invalid_state_overflow_and_batch(cuda,skip):
    cfg,drive,reward,budget=learning_workload(32,8,cuda)
    cfg,_=condition(cfg,reward,budget,"competitive")
    c=NativeCudaChunkLearningCircuit(cfg,skip_inactive_projection=skip)
    first=c.simulate(drive[:1],modulator=torch.zeros((1,1),device=cuda)).final_state
    l=c._learner
    el=torch.where(l.graph.is_inhibitory,0.,torch.full_like(first.plasticity.eligibility,1e30))
    bad=replace(first,plasticity=replace(first.plasticity,eligibility=el))
    previous=bad.to_sections(cfg)
    with pytest.raises(ValueError,match="chunk rejected"):
        c.simulate(drive[1:2],initial_state=bad,modulator=torch.full((1,1),1e30,device=cuda))
    _assert_sections(previous,bad.to_sections(cfg),rtol=0,atol=0)
    with pytest.raises(ValueError,match="batch one"):
        c.simulate(drive[:1].expand(-1,2,-1),modulator=torch.zeros((1,2),device=cuda))


def test_native_chunk_inactive_signed_zero_equivalence(cuda):
    cfg,drive,reward,budget=learning_workload(65,16,cuda)
    cfg,_=condition(cfg,reward,budget,"pair")
    base=NativeCudaChunkLearningCircuit(cfg)
    candidate=NativeCudaChunkLearningCircuit(cfg,skip_inactive_projection=True)
    first=base.simulate(torch.zeros_like(drive[:1])).final_state
    w=first.plasticity.weights_nS.clone()
    w[:,~cfg.connectivity.is_inhibitory]=-0.
    state=replace(first,plasticity=replace(first.plasticity,weights_nS=w))
    before=state.to_sections(cfg)
    def identical(a,b):
        for k in ("voltage_mV","adaptation_pA","excitatory_current_pA","inhibitory_current_pA","spikes"):
            x,y=getattr(a,k),getattr(b,k)
            assert torch.equal(x,y)
            if x.is_floating_point():assert torch.equal(torch.signbit(x),torch.signbit(y))
        for f in ("arrival_trace","post_trace","weights_nS","spike_history"):
            x,y=getattr(a.final_state.plasticity,f),getattr(b.final_state.plasticity,f)
            assert torch.equal(x,y)
            if x.is_floating_point():assert torch.equal(torch.signbit(x),torch.signbit(y))
        _assert_sections(a.final_state.to_sections(cfg),b.final_state.to_sections(cfg),rtol=0,atol=0)
    a=base.simulate(torch.zeros_like(drive[:8]),initial_state=state)
    b=candidate.simulate(torch.zeros_like(drive[:8]),initial_state=state)
    assert not bool(a.spikes.any())
    identical(a,b)
    a=base.simulate(drive,initial_state=state)
    b=candidate.simulate(drive,initial_state=state)
    assert bool(a.spikes.any())
    identical(a,b)
    _assert_sections(before,state.to_sections(cfg),rtol=0,atol=0)
