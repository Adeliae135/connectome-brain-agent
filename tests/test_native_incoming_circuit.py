"""Native CPU/CUDA precision and delayed checkpoint conformance."""
from dataclasses import replace
import os

import pytest
import torch
from core.prepared_heterogeneous_circuit import PreparedFixedCircuit
from core.heterogeneous_adex_circuit import HeterogeneousCircuitState
from evaluation.heterogeneous_circuit_benchmark import workload,_assert_sections
from evaluation.native_incoming_circuit import NativeIncomingFixedCircuit,NativeByteIncomingFixedCircuit,NativeSkipInactiveFixedCircuit,NativeSinglePassSellCircuit,NativeCudaBlockTunedSellCircuit,CPP_SOURCE,CUDA_SOURCE,byte_history_source,skip_inactive_source,single_pass_source,SINGLE_PASS_OLD,SINGLE_PASS_NEW,cuda_block_source,ARGS,cuda_bitpacked_source,NativeCudaBitpackedSellCircuit
from evaluation.metal_incoming_benchmark import threshold_check


def test_native_source_contains_explicit_bound_checks():
    for source in (CPP_SOURCE,CUDA_SOURCE):
        assert "native incoming tensor contract violated" in source
        assert "end>s.e" in source
        assert "source>=s.n" in source


@pytest.fixture(params=["cpu","cuda"])
def device(request):
    name=request.param
    if os.environ.get("CONNECTOME_NATIVE_COMPILE_TESTS")!="1":
        pytest.skip("native JIT compilation runs in dedicated hardware verification")
    selected=os.environ.get("CONNECTOME_NATIVE_TEST_DEVICE")
    if selected and selected!=name:
        pytest.skip("different explicit native hardware job")
    if name=="cuda" and not torch.cuda.is_available():
        pytest.skip("actual CUDA unavailable")
    return torch.device(name)


def assert_trace(cfg,a,b):
    assert torch.equal(a.spikes,b.spikes)
    for k in ("voltage_mV","adaptation_pA","excitatory_current_pA","inhibitory_current_pA"):
        torch.testing.assert_close(getattr(a,k),getattr(b,k),rtol=1e-4,atol=2e-3)
    _assert_sections(a.final_state.to_sections(cfg),b.final_state.to_sections(cfg),rtol=1e-4,atol=2e-3)


@pytest.mark.parametrize('layout',['csr','sell'])
def test_native_threshold(device,layout):
    cfg,_=workload(64,4,device)
    result=threshold_check(cfg,NativeIncomingFixedCircuit(cfg,layout=layout),PreparedFixedCircuit(cfg))
    assert result["spike_mismatches"]==0 and result["outside_voltage_tolerance"]==0


@pytest.mark.parametrize('layout',['csr','sell'])
def test_native_nonuniform_delays_and_restore(device,layout):
    cfg,drive=workload(64,16,device)
    cfg=replace(cfg,connectivity=replace(cfg.connectivity,
        weights_nS=torch.linspace(.125,.625,cfg.connectivity.edge_count,device=device)))
    drive.fill_(50.)
    drive[0,0,7]=100000.;drive[3,0,18]=-200.;drive[9,0,5]=100000.
    dense=PreparedFixedCircuit(cfg);native=NativeIncomingFixedCircuit(cfg,layout=layout)
    assert_trace(cfg,dense.simulate(drive),native.simulate(drive))
    assert native.last_native_host_calls==1 and native.last_native_dispatches==17
    first=dense.simulate(drive[:3]).final_state
    restored=HeterogeneousCircuitState.from_sections(first.to_sections(cfg),cfg,expected_logical_step=3)
    assert_trace(cfg,dense.simulate(drive[3:],initial_state=first),
                 native.simulate(drive[3:],initial_state=restored))
    # A chunk shorter than the maximum delay preserves unconsumed seeds.
    assert_trace(cfg,dense.simulate(drive[3:5],initial_state=first),
                 native.simulate(drive[3:5],initial_state=restored))


@pytest.mark.parametrize('layout',['csr','sell'])
def test_empty_graph_and_batch_rejection(device,layout):
    cfg,drive=workload(16,4,device)
    g=cfg.connectivity
    cfg=replace(cfg,connectivity=replace(g,pre_indices=g.pre_indices[:0],post_indices=g.post_indices[:0],
                 weights_nS=g.weights_nS[:0],is_inhibitory=g.is_inhibitory[:0]),delay_steps=())
    dense=PreparedFixedCircuit(cfg);native=NativeIncomingFixedCircuit(cfg)
    assert_trace(cfg,dense.simulate(drive),native.simulate(drive))
    with pytest.raises(ValueError,match="batch one"):
        native.simulate(drive.expand(-1,2,-1).clone())


def test_byte_source_only_changes_storage():
    for source in (CPP_SOURCE,CUDA_SOURCE):
        actual=byte_history_source(source)
        assert actual.startswith("#include <cstdint>\n")
        restored=(actual[len("#include <cstdint>\n"):]
            .replace("const uint8_t* spikes","const int* spikes")
            .replace("uint8_t* spikes","int* spikes")
            .replace("const uint8_t* sp,","const int* sp,")
            .replace("uint8_t* sp,","int* sp,")
            .replace("spikes[out]=uint8_t(emitted);","spikes[out]=int(emitted);")
            .replace("check_tensor(spikes,t*n,at::kByte,device)","check_tensor(spikes,t*n,at::kInt,device)")
            .replace("auto sp=spikes.data_ptr<uint8_t>();auto va=valid.data_ptr<int>();",
                     "auto sp=spikes.data_ptr<int>(),va=valid.data_ptr<int>();"))
        assert restored==source


@pytest.mark.parametrize("layout",["csr","sell"])
def test_byte_actual_threshold_and_restore(device,layout):
    cfg,drive=workload(65,32,device)
    cfg=replace(cfg,connectivity=replace(cfg.connectivity,
        weights_nS=torch.linspace(.125,.625,cfg.connectivity.edge_count,device=device)))
    drive.fill_(50.)
    drive[0,0,7]=100000.;drive[3,0,15]=100000.;drive[17,0,8]=100000.
    old=NativeIncomingFixedCircuit(cfg,layout=layout)
    byte=NativeByteIncomingFixedCircuit(cfg,layout=layout)
    dense=PreparedFixedCircuit(cfg)
    threshold=threshold_check(cfg,byte,dense)
    assert threshold["spike_mismatches"]==0 and threshold["outside_voltage_tolerance"]==0
    a=old.simulate(drive);b=byte.simulate(drive)
    assert torch.equal(a.spikes,b.spikes)
    for k in ("voltage_mV","adaptation_pA","excitatory_current_pA","inhibitory_current_pA"):
        torch.testing.assert_close(getattr(a,k),getattr(b,k),rtol=0,atol=0)
    _assert_sections(a.final_state.to_sections(cfg),b.final_state.to_sections(cfg),rtol=0,atol=0)
    assert byte.last_spike_history_bytes*4==old.last_spike_history_bytes==65*32*4
    from evaluation.metal_byte_sell_benchmark import check_streaming
    check=check_streaming(cfg,dense,byte,drive,chunk=16,reference_chunk=4)
    assert check["spike_mismatches"]==0 and check["restored_continuation"]=="passed"


def test_skip_only_inactive_load_products():
    for full in (CPP_SOURCE,CUDA_SOURCE):
        old=byte_history_source(full);new=skip_inactive_source(old)
        restored=new
        for index in ("j","address"):
            active=("                if(emitted>=0&&emitted<s.t){\n"
                    "                    uint8_t event=spikes[emitted*s.n+source];\n"
                    f"                    if(event!=0)sum=sum+float(event)*weights[{index}];\n"
                    "                }")
            original=("                if(emitted>=0&&emitted<s.t)\n"
                      f"                    sum=sum+float(spikes[emitted*s.n+source])*weights[{index}];")
            assert restored.count(active)==1
            restored=restored.replace(active,original)
        assert restored==old


@pytest.mark.parametrize("layout",["csr","sell"])
def test_skip_exact_signed_zero_and_small_weights(device,layout):
    cfg,drive=workload(65,32,device)
    w=torch.linspace(.125,.625,cfg.connectivity.edge_count,device=device)
    w[::5]=-0.0;w[1::5]=0.0;w[2::5]=torch.finfo(torch.float32).tiny
    assert bool(torch.signbit(w[::5]).all())
    cfg=replace(cfg,connectivity=replace(cfg.connectivity,weights_nS=w))
    drive.fill_(50.);drive[0,0,7]=100000.;drive[3,0,15]=100000.;drive[17,0,8]=100000.
    old=NativeByteIncomingFixedCircuit(cfg,layout=layout)
    candidate=NativeSkipInactiveFixedCircuit(cfg,layout=layout)
    dense=PreparedFixedCircuit(cfg)
    q=threshold_check(cfg,candidate,dense)
    assert q["spike_mismatches"]==0 and q["outside_voltage_tolerance"]==0
    a=old.simulate(drive);b=candidate.simulate(drive)
    assert torch.equal(a.spikes,b.spikes)
    for k in ("voltage_mV","adaptation_pA","excitatory_current_pA","inhibitory_current_pA"):
        torch.testing.assert_close(getattr(a,k),getattr(b,k),rtol=0,atol=0)
    _assert_sections(a.final_state.to_sections(cfg),b.final_state.to_sections(cfg),rtol=0,atol=0)
    from evaluation.metal_byte_sell_benchmark import check_streaming
    r=check_streaming(cfg,dense,candidate,drive,16,reference_chunk=4)
    assert r["spike_mismatches"]==0 and r["restored_continuation"]=="passed"


def test_single_pass_source_preserves_all_other_code():
    for source in (CPP_SOURCE,CUDA_SOURCE):
        old=skip_inactive_source(byte_history_source(source))
        new=single_pass_source(old)
        assert old.count(SINGLE_PASS_OLD)==1 and new.count(SINGLE_PASS_NEW)==1
        assert new.replace(SINGLE_PASS_NEW,SINGLE_PASS_OLD)==old
        assert SINGLE_PASS_NEW.count("key[address]")==1


@pytest.mark.parametrize("empty",[False,True])
def test_single_pass_exact_or_empty(device,empty):
    cfg,drive=workload(65,32,device)
    g=cfg.connectivity
    if empty:
        cfg=replace(cfg,connectivity=replace(g,pre_indices=g.pre_indices[:0],
            post_indices=g.post_indices[:0],weights_nS=g.weights_nS[:0],
            is_inhibitory=g.is_inhibitory[:0]),delay_steps=())
    else:
        w=torch.linspace(.125,.625,g.edge_count,device=device)
        w[::5]=-0.;w[1::5]=0.;w[2::5]=torch.finfo(torch.float32).tiny
        cfg=replace(cfg,connectivity=replace(g,weights_nS=w))
    drive.fill_(50.);drive[0,0,7]=100000.;drive[3,0,15]=100000.;drive[17,0,8]=100000.
    old=NativeSkipInactiveFixedCircuit(cfg,layout="sell")
    new=NativeSinglePassSellCircuit(cfg);dense=PreparedFixedCircuit(cfg)
    a=old.simulate(drive);b=new.simulate(drive)
    assert torch.equal(a.spikes,b.spikes)
    for k in ("voltage_mV","adaptation_pA","excitatory_current_pA","inhibitory_current_pA"):
        torch.testing.assert_close(getattr(a,k),getattr(b,k),rtol=0,atol=0)
    _assert_sections(a.final_state.to_sections(cfg),b.final_state.to_sections(cfg),rtol=0,atol=0)
    q=threshold_check(cfg,new,dense)
    assert q["spike_mismatches"]==0 and q["outside_voltage_tolerance"]==0
    from evaluation.metal_byte_sell_benchmark import check_streaming
    r=check_streaming(cfg,dense,new,drive,16,reference_chunk=4)
    assert r["spike_mismatches"]==0 and r["restored_continuation"]=="passed"


def test_block_tuning_only_changes_host_launch():
    old=single_pass_source(skip_inactive_source(byte_history_source(CUDA_SOURCE)))
    new=cuda_block_source(old)
    block='    TORCH_CHECK(block_size==64||block_size==128||block_size==256,"unsupported native CUDA block size");\n    int threads=int(block_size);'
    assert new.count(block)==1
    assert new.replace(block,"    int threads=128;").replace(
        "void native_cuda("+ARGS+",int64_t block_size){","void native_cuda("+ARGS+"){")==old
    for v in (0,32,129,True,128.0):
        with pytest.raises(ValueError,match="block size"):
            NativeCudaBlockTunedSellCircuit._validate_block_size(v)


def test_actual_cuda_block_size_parity(device):
    if device.type!="cuda":
        pytest.skip("actual CUDA required")
    cfg,drive=workload(65,32,device)
    ref=NativeSinglePassSellCircuit(cfg)
    candidate=NativeCudaBlockTunedSellCircuit(cfg)
    a=ref.simulate(drive)
    for block in (64,128,256):
        candidate.set_block_size(block)
        b=candidate.simulate(drive)
        assert torch.equal(a.spikes,b.spikes)
        for k in ("voltage_mV","adaptation_pA","excitatory_current_pA","inhibitory_current_pA"):
            torch.testing.assert_close(getattr(a,k),getattr(b,k),rtol=0,atol=0)
        _assert_sections(a.final_state.to_sections(cfg),b.final_state.to_sections(cfg),rtol=0,atol=0)
        from evaluation.metal_byte_sell_benchmark import check_streaming
        r=check_streaming(cfg,ref,candidate,drive,16,reference_chunk=4)
        assert r["spike_mismatches"]==0 and r["restored_continuation"]=="passed"
        assert all(v==0 for v in r["max_abs_trace_errors"].values())


def test_scaled_benchmark_shard_selection_and_atomic_progress(tmp_path):
    import json
    from evaluation.native_cuda_scaled_shard import select_plan,write_report
    assert len(select_plan((65536,131072,262144),("sparse","stress"),None))==12
    assert select_plan((131072,),("stress",),256)==[(131072,512,256,"stress")]
    with pytest.raises(ValueError,match="chunk"):
        select_plan((262144,),("sparse",),1024)
    with pytest.raises(ValueError,match="regime"):
        select_plan((65536,),("unknown",),512)
    path=tmp_path/"result.json"
    partial={"status":"in_progress","rows":[]}
    write_report(path,partial)
    assert json.loads(path.read_text())==partial
    completed={"status":"complete","rows":[{"neurons":131072}]}
    write_report(path,completed)
    assert json.loads(path.read_text())==completed
    assert list(tmp_path.iterdir())==[path]


def test_bitpacked_cuda_source_preserves_analog_equations():
    base=single_pass_source(skip_inactive_source(byte_history_source(CUDA_SOURCE)))
    candidate=cuda_bitpacked_source(base)
    assert candidate.count("__ballot_sync(0xffffffffu,event)")==1
    assert "bool event=false;" in candidate
    assert "if(i<s.n)event=step_one" in candidate
    assert "if((threadIdx.x&31)==0&&i<s.n)" in candidate
    assert "spikes[out]=uint8_t(emitted);" in candidate
    assert candidate[candidate.index("    float v=state[i]"):candidate.index("    return emitted;")]==base[base.index("    float v=state[i]"):base.index("\n}",base.index("    float v=state[i]"))]+"\n"
    for n in (1,31,32,33,65,127,128,129,131072):
        assert NativeCudaBitpackedSellCircuit.private_history_bytes(n,512)==((n+31)//32)*512*4


@pytest.mark.parametrize("n,empty",[(31,False),(32,False),(33,False),(65,False),(129,False),(65,True)])
def test_actual_cuda_bitpacked_tail_threshold_and_restore(device,n,empty):
    if device.type!="cuda":
        pytest.skip("actual CUDA required")
    cfg,drive=workload(n,32,device)
    g=cfg.connectivity
    if empty:
        cfg=replace(cfg,connectivity=replace(g,pre_indices=g.pre_indices[:0],
            post_indices=g.post_indices[:0],weights_nS=g.weights_nS[:0],
            is_inhibitory=g.is_inhibitory[:0]),delay_steps=())
    else:
        w=torch.linspace(.125,.625,g.edge_count,device=device)
        w[::5]=-0.;w[1::5]=0.;w[2::5]=torch.finfo(torch.float32).tiny
        cfg=replace(cfg,connectivity=replace(g,weights_nS=w))
    drive.fill_(50.)
    drive[0,0,0]=100000.;drive[3,0,-1]=100000.;drive[17,0,n//2]=100000.
    base=NativeSinglePassSellCircuit(cfg);candidate=NativeCudaBitpackedSellCircuit(cfg)
    a=base.simulate(drive);b=candidate.simulate(drive)
    assert torch.equal(a.spikes,b.spikes)
    for field in ("voltage_mV","adaptation_pA","excitatory_current_pA","inhibitory_current_pA"):
        torch.testing.assert_close(getattr(a,field),getattr(b,field),rtol=0,atol=0)
    _assert_sections(a.final_state.to_sections(cfg),b.final_state.to_sections(cfg),rtol=0,atol=0)
    q=threshold_check(cfg,candidate,PreparedFixedCircuit(cfg))
    assert q["spike_mismatches"]==q["outside_voltage_tolerance"]==0
    from evaluation.metal_byte_sell_benchmark import check_streaming
    r=check_streaming(cfg,base,candidate,drive,16,reference_chunk=4)
    assert r["spike_mismatches"]==0 and r["restored_continuation"]=="passed"
    assert all(v==0 for v in r["max_abs_trace_errors"].values())
    assert candidate.last_spike_history_bytes==n*16


def test_cuda_spike_only_source_omits_only_analog_stores():
    from evaluation.native_incoming_circuit import (
        cuda_spike_only_source,NATIVE_ANALOG_STORE,NATIVE_ANALOG_CONTRACT,NATIVE_SPIKE_ONLY_CONTRACT)
    base=cuda_bitpacked_source(single_pass_source(skip_inactive_source(byte_history_source(CUDA_SOURCE))))
    candidate=cuda_spike_only_source(base)
    assert candidate==base.replace(NATIVE_ANALOG_STORE,"").replace(NATIVE_ANALOG_CONTRACT,NATIVE_SPIKE_ONLY_CONTRACT)
    assert "&&RN_FINITE(ec)&&RN_FINITE(ic)&&RN_FINITE(total)" in candidate
    assert "spikes[out]=uint8_t(emitted);" in candidate
    assert "__ballot_sync(0xffffffffu,event)" in candidate


@pytest.mark.parametrize("n,empty",[(31,False),(65,False),(129,False),(65,True)])
def test_actual_cuda_spike_only_contract(device,n,empty):
    if device.type!="cuda":
        pytest.skip("actual CUDA required")
    from core.prepared_heterogeneous_circuit import PreparedSpikeTrace
    from evaluation.native_incoming_circuit import NativeCudaSpikeOnlyCircuit
    from evaluation.metal_spike_only_benchmark import check_streaming,threshold_check as spike_threshold
    cfg,drive=workload(n,32,device)
    g=cfg.connectivity
    if empty:
        cfg=replace(cfg,connectivity=replace(g,pre_indices=g.pre_indices[:0],
            post_indices=g.post_indices[:0],weights_nS=g.weights_nS[:0],
            is_inhibitory=g.is_inhibitory[:0]),delay_steps=())
    else:
        w=torch.linspace(.125,.625,g.edge_count,device=device)
        w[::5]=-0.;w[1::5]=0.;w[2::5]=torch.finfo(torch.float32).tiny
        cfg=replace(cfg,connectivity=replace(g,weights_nS=w))
    drive.fill_(50.)
    drive[0,0,0]=100000.;drive[3,0,-1]=100000.;drive[17,0,n//2]=100000.
    full=NativeCudaBitpackedSellCircuit(cfg);spike=NativeCudaSpikeOnlyCircuit(cfg);dense=PreparedFixedCircuit(cfg)
    r=check_streaming(cfg,dense,full,spike,drive,16,reference_chunk=4)
    assert r["exact_native_checkpoint"] and r["restored_continuation"]=="passed"
    assert full.last_analog_trace_bytes==16*n*16 and spike.last_analog_trace_bytes==4
    assert spike.last_spike_history_bytes==n*16
    assert spike_threshold(cfg,full,spike,dense)["spike_mismatches"]==0
    out=spike.simulate_spikes(drive)
    assert isinstance(out,PreparedSpikeTrace) and out.spikes.dtype==torch.bool
    assert not hasattr(out,"voltage_mV")
    with pytest.raises(ValueError,match="explicit simulate_spikes"):
        spike.simulate(drive)
    state=out.final_state
    before=state.to_sections(cfg)
    invalid=drive.clone();invalid[0,0,0]=float("nan")
    with pytest.raises(ValueError,match="current must be finite"):
        spike.simulate_spikes(invalid,initial_state=state)
    _assert_sections(before,state.to_sections(cfg),rtol=0,atol=0)


@pytest.mark.parametrize("window",[64,128,256,512])
def test_degree_balanced_sell_canonical_rows(window):
    from evaluation.native_degree_balanced_layout import degree_balanced_layout,degree_permutation
    from evaluation.metal_sell_circuit import sell_layout
    cfg,_=workload(129,16,torch.device("cpu"))
    g=cfg.connectivity
    g=replace(g,weights_nS=torch.linspace(.125,.625,g.edge_count))
    n=g.n_post
    p,d,k,w=sell_layout(g,cfg.delay_steps,cfg.max_delay)
    pp,pre,kk,ww=degree_balanced_layout(g,cfg.delay_steps,cfg.max_delay,window=window)
    degree,forward,inverse=pre.split(n)
    assert torch.equal(inverse[forward.long()].long(),torch.arange(n))
    assert bool((torch.arange(n)//window==forward.long()//window).all())
    assert kk.numel()<=k.numel()
    for i in range(n):
        row=int(inverse[i]);count=int(d[i])
        assert forward[row]==i and degree[row]==count
        original=p[i//32]+torch.arange(count)*32+i%32
        sorted_row=pp[row//32]+torch.arange(count)*32+row%32
        assert torch.equal(k[original],kk[sorted_row])
        assert torch.equal(w[original],ww[sorted_row])
    forward,inverse=degree_permutation(torch.zeros(n,dtype=torch.long),window)
    assert torch.equal(forward,torch.arange(n)) and torch.equal(inverse,torch.arange(n))


def test_degree_balanced_cuda_source_keeps_checked_canonical_state():
    from evaluation.native_incoming_circuit import cuda_degree_balanced_source
    base=single_pass_source(skip_inactive_source(byte_history_source(CUDA_SOURCE)))
    candidate=cuda_degree_balanced_source(base)
    assert "check_tensor(pre,3*n,at::kInt,device)" in candidate
    assert "pr[2*s.n+i]!=row" in candidate and "pre[2*s.n+i]!=row" in candidate
    assert "valid[row]=int(bool(valid[row])" in candidate
    assert "pending[canonical]=a.ok?a.e:-1.0f" in candidate
    assert candidate[candidate.index("    float v=state[i]"):candidate.index("    valid[row]")]==base[base.index("    float v=state[i]"):base.index("    valid[i]")]
    assert "source>=s.n" in candidate and "base<0||bound<base" in candidate


@pytest.mark.parametrize("n,empty",[(65,False),(129,False),(257,False),(65,True)])
def test_actual_cuda_degree_balanced_canonical_checkpoint(device,n,empty):
    if device.type!="cuda":
        pytest.skip("actual CUDA required")
    from evaluation.native_incoming_circuit import NativeCudaDegreeBalancedCircuit
    cfg,drive=workload(n,32,device)
    g=cfg.connectivity
    if empty:
        cfg=replace(cfg,connectivity=replace(g,pre_indices=g.pre_indices[:0],
            post_indices=g.post_indices[:0],weights_nS=g.weights_nS[:0],
            is_inhibitory=g.is_inhibitory[:0]),delay_steps=())
    else:
        w=torch.linspace(.125,.625,g.edge_count,device=device)
        w[::5]=-0.;w[1::5]=0.;w[2::5]=torch.finfo(torch.float32).tiny
        cfg=replace(cfg,connectivity=replace(g,weights_nS=w))
    drive.fill_(50.);drive[0,0,0]=100000.;drive[3,0,-1]=100000.;drive[17,0,n//2]=100000.
    full=NativeSinglePassSellCircuit(cfg);candidate=NativeCudaDegreeBalancedCircuit(cfg,window=128)
    a=full.simulate(drive);b=candidate.simulate(drive)
    assert torch.equal(a.spikes,b.spikes)
    for k in ("voltage_mV","adaptation_pA","excitatory_current_pA","inhibitory_current_pA"):
        torch.testing.assert_close(getattr(a,k),getattr(b,k),rtol=0,atol=0)
    _assert_sections(a.final_state.to_sections(cfg),b.final_state.to_sections(cfg),rtol=0,atol=0)
    q=threshold_check(cfg,candidate,PreparedFixedCircuit(cfg))
    assert q["spike_mismatches"]==q["outside_voltage_tolerance"]==0
    from evaluation.metal_byte_sell_benchmark import check_streaming
    r=check_streaming(cfg,full,candidate,drive,16,reference_chunk=4)
    assert r["spike_mismatches"]==0 and r["restored_continuation"]=="passed"
    assert all(v==0 for v in r["max_abs_trace_errors"].values())
    assert candidate._incoming[2].numel()<=full._incoming[2].numel()
    state=b.final_state;before=state.to_sections(cfg)
    # Corrupt private forward map; device validity must fail closed.
    original=int(candidate._incoming[1][n])
    candidate._incoming[1][n]=-1
    try:
        with pytest.raises(ValueError,match="chunk rejected"):
            candidate.simulate(drive[:2],initial_state=state)
        _assert_sections(before,state.to_sections(cfg),rtol=0,atol=0)
    finally:
        candidate._incoming[1][n]=original
