import copy
import pytest
import torch
from core.context_sequence_memory import ContextSequenceConfig
from core.contextual_recurrent_circuit import ContextualRecurrentCircuit
from core.recurrent_predictive_conductance_circuit import RecurrentPredictiveConductanceCircuit
from core.eligibility_traces import ThreeFactorSTDPParameters
from core.sparse_connectivity import SparseConnectivity

def graph(pre,post,weights,n):
    return SparseConnectivity(pre_indices=torch.tensor(pre,dtype=torch.int64),
        post_indices=torch.tensor(post,dtype=torch.int64),weights_nS=torch.tensor(weights,dtype=torch.float32),
        is_inhibitory=torch.zeros(len(pre),dtype=torch.bool),n_pre=n,n_post=n)

def wrapper():
    n=4;g=graph(list(range(n)),list(range(n)),[200.]*n,n)
    recurrent=graph([0,1,2,3],[1,2,3,0],[20.]*n,n)
    p=ThreeFactorSTDPParameters(weight_max=200.)
    c=RecurrentPredictiveConductanceCircuit(g,recurrent,recurrent_delay_steps=2,
       sensory_plasticity_parameters=p,recurrent_plasticity_parameters=p)
    return ContextualRecurrentCircuit(c,ContextSequenceConfig(n+1,2,n,128,2,.6))

def exact(a,b):
    if isinstance(a,torch.Tensor):
        assert isinstance(b,torch.Tensor) and torch.equal(a,b)
    elif isinstance(a,dict):
        assert a.keys()==b.keys()
        for k in a:exact(a[k],b[k])
    elif isinstance(a,(list,tuple)):
        assert type(a)==type(b) and len(a)==len(b)
        for u,v in zip(a,b,strict=True):exact(u,v)
    else:assert a==b

def test_actual_spike_observer_does_not_change_circuit():
    m=wrapper();s=m.initial_state(2);base=m.circuit.initial_state(2)
    observed=[]
    for t in range(12):
        inp=torch.zeros((2,4),dtype=torch.float32)
        inp[0,t%4]=1.;inp[1,(t+2)%4]=1.
        base,r=m.circuit.step(inp,base,step_index=t,dt_ms=5.)
        s,o=m.step(inp,s,step_index=t,dt_ms=5.)
        exact(base.to_sections(),s.circuit.to_sections())
        assert torch.equal(r.neural.spikes,o.circuit.neural.spikes)
        assert torch.equal(r.neural.event_indices,o.circuit.neural.event_indices)
        for b in range(2):
            ids=r.neural.event_indices[r.neural.spikes]
            ref=tuple(sorted(ids[ids[:,0]==b,1].tolist())) or (m.neurons,)
            assert o.patterns[b]==ref
        observed.extend(o.patterns)
    assert any(p!=(m.neurons,) for p in observed)
    assert all(c.step==11 for c in s.contexts)
    restored=m.restore_state(m.to_sections(s))
    inp=torch.zeros((2,4),dtype=torch.float32)
    a,x=m.step(inp,s,step_index=12,dt_ms=5.,learn_context=False)
    b,y=m.step(inp,restored,step_index=12,dt_ms=5.,learn_context=False)
    exact(a.circuit.to_sections(),b.circuit.to_sections())
    assert a.contexts==b.contexts and x.observations==y.observations
    assert [c.rows for c in a.contexts]==[c.rows for c in s.contexts]

def test_silence_duplicates_and_false_events_distinguished():
    m=wrapper()
    indices=torch.tensor([[0,1],[1,2]],dtype=torch.int64)
    assert m._patterns(indices,torch.tensor([False,True]),2)==((4,),(2,))
    with pytest.raises(ValueError,match="duplicate"):
        m._patterns(torch.tensor([[0,1],[0,1]]),torch.tensor([True,True]),2)
    with pytest.raises(ValueError,match="invalid"):
        m._patterns(torch.tensor([[0,4]]),torch.tensor([True]),2)

def test_context_step_and_restore_are_tied_to_circuit():
    m=wrapper();s=m.initial_state(1)
    s,_=m.step(torch.ones((1,4)),s,step_index=0,dt_ms=5.)
    bad=copy.deepcopy(m.to_sections(s))
    bad["contextual_recurrent"]["contexts"][0]["context_sequence_memory"]["step"]=1
    with pytest.raises(ValueError,match="logical steps"):
        m.restore_state(bad)
    with pytest.raises(ValueError,match="boundaries"):
        m.step(torch.ones((1,4)),s,step_index=1,dt_ms=5.,reset_context_streams=(1,))

def test_frozen_actual_circuit_benchmark():
    from evaluation.contextual_spike_benchmark import run
    d=run()
    assert d["same_spike_trace"] and len(d["observed_patterns"])==144
    assert d["rows"]["1"]["observed_spike_steps"]>0
    for r in d["rows"].values():
        assert 0<=r["accepted_correct"]<=r["accepted"]<=72
        assert 0<=r["forced_correct"]<=r["known"]<=72
        assert r["learned_transitions"]>0
        assert r["observed_distinct_patterns"]>=1
