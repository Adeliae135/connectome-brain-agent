"""SELL incoming order, packed index bounds, and actual MPS parity."""
from types import SimpleNamespace
from dataclasses import replace
import pytest
import torch

from evaluation.heterogeneous_circuit_benchmark import workload,_assert_sections
from evaluation.metal_sell_circuit import sell_layout,MetalSellFixedCircuit,SOURCE_MASK,SOURCE_BITS
from evaluation.metal_incoming_circuit import MetalIncomingFixedCircuit
from evaluation.metal_incoming_benchmark import threshold_check
from core.prepared_heterogeneous_circuit import PreparedFixedCircuit


def assert_trace(cfg,a,b):
    assert torch.equal(a.spikes,b.spikes)
    for name in ('voltage_mV','adaptation_pA','excitatory_current_pA','inhibitory_current_pA'):
        torch.testing.assert_close(getattr(a,name),getattr(b,name),rtol=1e-4,atol=2e-3)
    _assert_sections(a.final_state.to_sections(cfg),b.final_state.to_sections(cfg),rtol=1e-4,atol=2e-3)


def test_layout_order_partial_final_block():
    cfg,_=workload(37,4,torch.device("cpu"))
    g=cfg.connectivity
    ptr,length,keys,w=sell_layout(g,cfg.delay_steps,cfg.max_delay)
    assert len(ptr)==3 and len(length)==37
    for target in range(37):
        rows=[i for i,x in enumerate(g.post_indices.tolist()) if x==target]
        rows.sort(key=lambda i:((cfg.max_delay-cfg.delay_steps[i])*2+int(g.is_inhibitory[i]),i))
        assert int(length[target])==len(rows)
        index=int(ptr[target//32])+torch.arange(len(rows))*32+target%32
        packed=keys[index.long()]
        assert (packed&SOURCE_MASK).tolist()==g.pre_indices[rows].tolist()
        assert (packed>>SOURCE_BITS).tolist()==[(cfg.max_delay-cfg.delay_steps[i])*2+int(g.is_inhibitory[i]) for i in rows]
        assert w[index.long()].tolist()==g.weights_nS[rows].tolist()


def test_packed_domains_reject_before_allocation():
    with pytest.raises(ValueError,match="packed"):
        sell_layout(SimpleNamespace(n_pre=(1<<20)+1,n_post=1,edge_count=0),(),1)
    with pytest.raises(ValueError,match="packed"):
        sell_layout(SimpleNamespace(n_pre=1,n_post=1,edge_count=0),(),1025)


@pytest.fixture
def mps():
    if not torch.backends.mps.is_available():
        pytest.skip("actual MPS unavailable")
    return torch.device("mps")


def test_actual_sell_nonuniform_delayed_chunk(mps):
    cfg,drive=workload(37,19,mps)
    weights=torch.linspace(.125,.625,cfg.connectivity.edge_count,device=mps)
    cfg=replace(cfg,connectivity=replace(cfg.connectivity,weights_nS=weights))
    drive.fill_(50.);drive[0,0,7]=100000.;drive[3,0,18]=100000.;drive[9,0,5]=100000.
    dense=PreparedFixedCircuit(cfg)
    csr=MetalIncomingFixedCircuit(cfg)
    sell=MetalSellFixedCircuit(cfg)
    ref=dense.simulate(drive)
    assert_trace(cfg,ref,sell.simulate(drive))
    assert_trace(cfg,csr.simulate(drive),sell.simulate(drive))
    init=dense.simulate(drive[:3]).final_state
    assert_trace(cfg,dense.simulate(drive[3:],initial_state=init),
                 sell.simulate(drive[3:],initial_state=init))
    assert sell.last_native_dispatches==17


def test_empty_layout_and_threshold(mps):
    cfg,drive=workload(17,8,mps)
    g=cfg.connectivity
    empty=replace(cfg,connectivity=replace(g,pre_indices=g.pre_indices[:0],post_indices=g.post_indices[:0],
                 weights_nS=g.weights_nS[:0],is_inhibitory=g.is_inhibitory[:0]),delay_steps=())
    a=PreparedFixedCircuit(empty); b=MetalSellFixedCircuit(empty)
    assert_trace(empty,a.simulate(drive),b.simulate(drive))
    q=threshold_check(cfg,MetalSellFixedCircuit(cfg),PreparedFixedCircuit(cfg))
    assert q["spike_mismatches"]==0 and q["outside_voltage_tolerance"]==0
