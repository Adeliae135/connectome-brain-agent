"""Native incoming layout and actual Metal circuit numerical tests."""
from dataclasses import replace

import pytest
import torch

from core.prepared_heterogeneous_circuit import PreparedFixedCircuit
from core.heterogeneous_adex_circuit import HeterogeneousCircuitState
from evaluation.heterogeneous_circuit_benchmark import workload,_assert_sections
from evaluation.metal_incoming_circuit import MetalIncomingFixedCircuit,incoming_layout
from evaluation.metal_incoming_benchmark import threshold_check,run


def test_stable_incoming_layout():
    cfg,_=workload(32,4,torch.device("cpu"))
    g=cfg.connectivity
    ptr,pre,key,weights=incoming_layout(g,cfg.delay_steps,cfg.max_delay)
    for post in range(g.n_post):
        rows=[i for i,x in enumerate(g.post_indices.tolist()) if x==post]
        rows.sort(key=lambda i:((cfg.max_delay-cfg.delay_steps[i])*2+int(g.is_inhibitory[i]),i))
        a,b=int(ptr[post]),int(ptr[post+1])
        assert pre[a:b].tolist()==g.pre_indices[rows].tolist()
        assert weights[a:b].tolist()==g.weights_nS[rows].tolist()
        assert key[a:b].tolist()==[(cfg.max_delay-cfg.delay_steps[i])*2+int(g.is_inhibitory[i]) for i in rows]


@pytest.fixture
def mps():
    if not torch.backends.mps.is_available():
        pytest.skip("actual Metal unavailable")
    return torch.device("mps")


def assert_trace(cfg,a,b):
    assert torch.equal(a.spikes,b.spikes)
    for field in ("voltage_mV","adaptation_pA","excitatory_current_pA","inhibitory_current_pA"):
        torch.testing.assert_close(getattr(a,field),getattr(b,field),rtol=1e-4,atol=2e-3)
    _assert_sections(a.final_state.to_sections(cfg),b.final_state.to_sections(cfg),rtol=1e-4,atol=2e-3)


def test_delays_and_arbitrary_restore(mps):
    cfg,drive=workload(64,16,mps)
    # Nonuniform positive weights and arbitrary delayed emissions.
    weights=torch.linspace(.125,.625,cfg.connectivity.edge_count,device=mps)
    cfg=replace(cfg,connectivity=replace(cfg.connectivity,weights_nS=weights))
    drive.fill_(50.)
    drive[0,0,7]=100000.
    drive[3,0,18]=100000.
    drive[9,0,5]=100000.
    dense=PreparedFixedCircuit(cfg)
    metal=MetalIncomingFixedCircuit(cfg)
    full=dense.simulate(drive)
    got=metal.simulate(drive)
    assert_trace(cfg,full,got)
    assert metal.last_native_dispatches==17
    first=dense.simulate(drive[:5]).final_state
    restored=HeterogeneousCircuitState.from_sections(first.to_sections(cfg),cfg,expected_logical_step=5)
    assert_trace(cfg,dense.simulate(drive[5:],initial_state=first),
                 metal.simulate(drive[5:],initial_state=restored))
    # Also exercise a chunk shorter than the largest delay, so pending
    # source state is partly unconsumed on the next restore.
    first=dense.simulate(drive[:2]).final_state
    assert_trace(cfg,dense.simulate(drive[2:4],initial_state=first),
                 metal.simulate(drive[2:4],initial_state=first))


def test_threshold_cancellation(mps):
    cfg,_=workload(64,16,mps)
    a=PreparedFixedCircuit(cfg)
    b=MetalIncomingFixedCircuit(cfg)
    q=threshold_check(cfg,b,a)
    assert q["spike_mismatches"]==0 and q["outside_voltage_tolerance"]==0


def test_empty_graph_and_invalid_batch(mps):
    cfg,drive=workload(16,4,mps)
    g=cfg.connectivity
    cfg=replace(cfg,connectivity=replace(g,pre_indices=g.pre_indices[:0],post_indices=g.post_indices[:0],
            weights_nS=g.weights_nS[:0],is_inhibitory=g.is_inhibitory[:0]),delay_steps=())
    a=PreparedFixedCircuit(cfg)
    b=MetalIncomingFixedCircuit(cfg)
    assert_trace(cfg,a.simulate(drive),b.simulate(drive))
    with pytest.raises(ValueError,match="batch one"):
        b.simulate(drive.expand(-1,2,-1).clone())


def test_cpu_cannot_silently_fallback():
    cfg,_=workload(16,4,torch.device("cpu"))
    with pytest.raises(RuntimeError,match="actual MPS"):
        MetalIncomingFixedCircuit(cfg)
