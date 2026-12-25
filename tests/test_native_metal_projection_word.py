"""Exact target-local packed projection metadata and actual Metal parity."""
from dataclasses import replace
import os
import pytest
import torch
from core.prepared_heterogeneous_circuit import PreparedLearningCircuit
from core.heterogeneous_adex_circuit import HeterogeneousCircuitState
from evaluation.heterogeneous_circuit_benchmark import _assert_sections
from evaluation.heterogeneous_learning_benchmark import learning_workload,condition
from evaluation.native_cuda_dynamic_projection import projection_layout
from evaluation.native_cuda_learning_chunk import budget_layout
from evaluation.native_metal_learning_chunk import (METAL_SOURCE,NativeMetalLearningCircuit,pack_projection_word,
    projection_word_source,single_pass_projection_source,target_major_permutation,remap_edge_rows)

def exact(cfg,a,b):
    for field in ("spikes","voltage_mV","adaptation_pA","excitatory_current_pA","inhibitory_current_pA"):
        x,y=getattr(a,field),getattr(b,field)
        assert torch.equal(x,y)
        if x.is_floating_point():assert torch.equal(torch.signbit(x),torch.signbit(y))
    for k in ("arrival_trace","post_trace","weights_nS","spike_history","eligibility"):
        x,y=getattr(a.final_state.plasticity,k,None),getattr(b.final_state.plasticity,k,None)
        if x is None:assert y is None;continue
        assert torch.equal(x,y)
        if x.is_floating_point():assert torch.equal(torch.signbit(x),torch.signbit(y))
    _assert_sections(a.final_state.to_sections(cfg),b.final_state.to_sections(cfg),rtol=0,atol=0)

@pytest.mark.parametrize("n",[1,65,1025])
def test_projection_word_roundtrip(n):
    cfg,_,_,_=learning_workload(n,4,torch.device("cpu"))
    g=cfg.connectivity;d=cfg.max_delay;e=g.edge_count
    ptr,degree,key,rows,present=projection_layout(g,cfg.delay_steps,d)
    bptr,_=budget_layout(g)
    order,inverse=target_major_permutation(g.post_indices,n)
    rows=remap_edge_rows(rows,order,inverse)
    word,(sb,gb)=pack_projection_word(ptr,degree,key,rows,bptr,n,d,e)
    decoded=0
    for i in range(n):
        for rank in range(int(degree[i])):
            addr=int(ptr[i//32])+rank*32+i%32
            k,v=int(key[addr]),int(word[addr])
            assert (v&((1<<sb)-1))==(k&1048575)
            assert ((v>>sb)&((1<<gb)-1))==(k>>20)
            assert int(bptr[i])+(v>>(sb+gb))==int(rows[addr])
            decoded+=1
    assert decoded==e
    if e:
        bad=rows.clone();addr=int((rows>=0).nonzero()[0]);bad[addr]=-1
        with pytest.raises(ValueError,match="row"):pack_projection_word(ptr,degree,key,bad,bptr,n,d,e)
        bad=bptr.clone();bad[-1]+=1
        with pytest.raises(ValueError,match="pointer"):pack_projection_word(ptr,degree,key,rows,bad,n,d,e)

def test_projection_word_source_and_empty():
    s=single_pass_projection_source(METAL_SOURCE)
    c=projection_word_source(s,(16,3))
    assert "group=(packed>>16)&7" in c and "offset=packed>>19" in c
    assert "row_base+offset" in c and "offset>=row_end-row_base" in c
    assert "row_end-row_base!=end" in c
    assert c[c.index("inline float clip_local"):]==s[s.index("inline float clip_local"):]
    def i(x):return torch.tensor(x,dtype=torch.int32)
    w,b=pack_projection_word(i([0,0]),i([0]),i([0]),i([-1]),i([0,0]),1,1,0)
    assert w.tolist()==[0] and b==(1,1)
    cfg,_,_,_=learning_workload(8,4,torch.device("cpu"))
    with pytest.raises(TypeError):NativeMetalLearningCircuit(cfg,projection_word=1)
    with pytest.raises(ValueError,match="requires"):NativeMetalLearningCircuit(cfg,projection_word=True)

@pytest.fixture
def mps():
    if os.environ.get("CONNECTOME_NATIVE_TEST_DEVICE")!="mps":pytest.skip("dedicated actual Metal job")
    if not torch.backends.mps.is_available():pytest.fail("actual MPS unavailable")
    return torch.device("mps")

@pytest.mark.parametrize("mode",["pair","reward","competitive"])
@pytest.mark.parametrize("empty",[False,True])
def test_projection_word_actual_exact(mps,mode,empty):
    cfg,drive,reward,budget=learning_workload(65,20,mps)
    if empty:
        g=cfg.connectivity
        cfg=replace(cfg,connectivity=replace(g,pre_indices=g.pre_indices[:0],post_indices=g.post_indices[:0],
            weights_nS=g.weights_nS[:0],is_inhibitory=g.is_inhibitory[:0]),delay_steps=())
    cfg,signal=condition(cfg,reward,budget,mode)
    opts=dict(packed_edge_indices=True,single_pass_projection=True,shared_post_factor=True,budget_identity=True,
              target_major=True,aggregate_edge_validity=True,target_block=True)
    a=NativeMetalLearningCircuit(cfg,**opts);b=NativeMetalLearningCircuit(cfg,projection_word=True,**opts)
    state=a.simulate(drive[:3],modulator=None if signal is None else signal[:3]).final_state
    state=HeterogeneousCircuitState.from_sections(state.to_sections(cfg),cfg,expected_logical_step=3)
    before=state.to_sections(cfg);x=drive[3:];r=None if signal is None else signal[3:]
    p=a.simulate(x,initial_state=state,modulator=r);q=b.simulate(x,initial_state=state,modulator=r)
    exact(cfg,p,q)
    ref=PreparedLearningCircuit(cfg).simulate(x,initial_state=state,modulator=r)
    assert torch.equal(ref.spikes,q.spikes)
    for k in ("voltage_mV","adaptation_pA","excitatory_current_pA","inhibitory_current_pA"):
        torch.testing.assert_close(getattr(ref,k),getattr(q,k),rtol=1e-4,atol=2e-3)
    _assert_sections(ref.final_state.to_sections(cfg),q.final_state.to_sections(cfg),rtol=1e-4,atol=2e-3)
    assert a.last_native_dispatches==b.last_native_dispatches
    _assert_sections(before,state.to_sections(cfg),rtol=0,atol=0)
    if not empty:
        key=b._native_layout[2];old=key[0].clone()
        try:
            key[0]=-1
            with pytest.raises(ValueError,match="chunk rejected"):b.simulate(x[:1],initial_state=state,modulator=None if r is None else r[:1])
            _assert_sections(before,state.to_sections(cfg),rtol=0,atol=0)
        finally:key[0]=old

def test_projection_word_shader_invalid_offset(mps):
    from evaluation.native_metal_learning_chunk import build_metal_learning
    def i(x):return torch.tensor(x,dtype=torch.int32,device=mps)
    def f(x):return torch.tensor(x,dtype=torch.float32,device=mps)
    # One live target and one delayed excitatory edge. Shader receives raw
    # buffers here to exercise its own bounds latch independently of guards.
    lib=build_metal_learning(single_pass_projection=True,projection_word_bits=(1,1))
    sp=torch.ones(1,dtype=torch.uint8,device=mps)
    present=torch.tensor([1,0],dtype=torch.uint8,device=mps)
    for word,ptr,want in ((0,[0,1],True),(4,[0,1],False),(0,[0,2],False),(-1,[0,1],False)):
        pe=f([0]);pi=f([0]);ok=i([1])
        lib.emit_project(sp,f([.25]),i([0,32]),i([1]),i([word]+[0]*31),i(ptr),present,
            pe,pi,ok,i([1,1,0,1,2,1,32]),i([0]),threads=[1,1,1],group_size=[1,1,1])
        torch.mps.synchronize()
        assert bool((ok==1).all())==want
        assert float(pe)==(.25 if want else 0.)

def test_projection_word_memory_ledger_retains_original_gate():
    from evaluation.native_metal_projection_word import planning_projection_word
    assert planning_projection_word(512)["required_bytes"]==3440124928
    p=planning_projection_word(256)
    assert p["required_bytes"]==3355443200 and p["native_state_limit"]==10000000
    assert p["floor_bytes"]==3221225472 and p["extra_headroom_bytes"]==134217728
    assert p["ledger"]["second_static_layout_reserve"]==134217728
    assert p["ledger"]["native_trace_reserve"]==570425344
    with pytest.raises(ValueError):planning_projection_word(384)

def test_projection_word_131k_ledger_no_state_cap_relaxation():
    from evaluation.native_metal_projection_word import planning_projection_word
    p=planning_projection_word(512,131072)
    assert p["required_bytes"]==5806498816
    assert p["native_state_elements"]==6946816 and p["native_state_limit"]==10000000 and p["state_allowed"]
    assert p["extra_headroom_bytes"]==268435456 and p["ledger"]["second_static_layout_reserve"]==268435456
    assert p["ledger"]["native_trace_reserve"]==2281701376 and p["ledger"]["reference_trace_reserve"]==570425344
    assert planning_projection_word(256,131072)["required_bytes"]==4262990848
    for n in (0,65535,262144):
        with pytest.raises(ValueError,match="scale"):planning_projection_word(512,n)

def test_131k_streamed_original_cpu_proof():
    if os.environ.get("CONNECTOME_M4PRO_SCALE_PROOF")!="1":pytest.skip("bounded large-memory dedicated job only")
    from evaluation.native_metal_streamed_drive import create_streamed_workload,generated_chunks
    dev=torch.device("cpu");n=131072;steps=1024
    cfg,drive,reward,budget=learning_workload(n,steps,dev)
    candidate,base,b2=create_streamed_workload(n,dev)
    assert cfg.fingerprint()==candidate.fingerprint() and b2==budget
    count=0
    for end,c,r in generated_chunks(base,steps,512,dev):
        assert torch.equal(c,drive[end-c.shape[0]:end]) and torch.equal(r,reward[end-r.shape[0]:end])
        count+=c.numel();del c,r
    assert count==n*steps
