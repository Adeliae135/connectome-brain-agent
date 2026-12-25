import os
import pytest
import torch
from core.heterogeneous_adex_circuit import HeterogeneousCircuitState
from evaluation.native_metal_chunk_boundary_profile import (
    BoundaryProbe, BoundaryLibrary, ProfiledMetalLearningCircuit, PHASES, summarize,
)
from evaluation.native_metal_learning_profile import exact,event_interval_available
from evaluation.native_metal_learning_chunk import NativeMetalLearningCircuit
from evaluation.native_metal_combined_scale import COMMON
from evaluation.heterogeneous_learning_benchmark import learning_workload,condition

def test_boundary_proxy_does_not_wait_per_step():
    synced=[];seen=[];clock=iter(range(7))
    class Lib:
        def integrate_step(self,x):seen.append(("integrate",x));return x
        def emit_project(self,x):seen.append(("emit",x));return x
        def update_edge(self,x):seen.append(("edge",x));return x
        def finish_post_history(self,x):seen.append(("finish",x));return x
    p=BoundaryProbe(lambda:synced.append(1),lambda:next(clock))
    p.mark("public_enter");p.mark("native_enter")
    proxy=BoundaryLibrary(Lib(),p)
    for i in range(3):
        assert proxy.integrate_step(i)==proxy.emit_project(i)==proxy.update_edge(i)==i
    assert len(synced)==3
    assert proxy.finish_post_history(3)==3
    p.mark("native_exit");p.mark("public_exit")
    assert seen==[(k,i) for i in range(3) for k in ("integrate","emit","edge")]+[("finish",3)]
    assert len(synced)==6
    r=p.report()
    assert r["wall_ms"]==dict.fromkeys(PHASES,1000.)
    assert r["profiled_public_ms"]==6000. and r["mps_event_stream_ms"] is None
    r["input_generation_ms"]=1
    assert summarize([r,r])["input_generation_ms"]==2
    assert summarize([r,r])["mps_event_valid_chunks"]==0

@pytest.mark.parametrize("event_value,expected",[(3.5,3.5),(0,None),(float("nan"),None)])
def test_event_interval_only_when_valid(event_value,expected):
    class Event:
        def record(self):pass
        def elapsed_time(self,other):return event_value
    p=BoundaryProbe(lambda:None,iter(range(7)).__next__,Event)
    p.mark("public_enter");p.mark("native_enter");p.start_dispatch();p.finish_dispatch()
    p.mark("native_exit");p.mark("public_exit")
    r=p.report()
    assert r["mps_event_stream_ms"]==expected
    assert bool(r["mps_event_error"])==(expected is None)

def test_invalid_marker_order_and_incomplete():
    p=BoundaryProbe(lambda:None,lambda:0.)
    with pytest.raises(RuntimeError,match="order"):p.mark("native_enter")
    with pytest.raises(RuntimeError,match="incomplete"):p.report()
    p=BoundaryProbe(lambda:None,iter([1.,0.]).__next__)
    p.mark("public_enter")
    with pytest.raises(RuntimeError,match="clock"):p.mark("native_enter")

def test_actual_boundary_probe_exact_outputs_and_restore():
    if os.environ.get("CONNECTOME_NATIVE_TEST_DEVICE")!="mps":
        pytest.skip("actual dedicated MPS job required")
    if not torch.backends.mps.is_available():pytest.fail("actual MPS unavailable")
    cfg,drive,reward,budget=learning_workload(65,32,torch.device("mps"))
    cfg,signal=condition(cfg,reward,budget,"competitive")
    opts=dict(COMMON,target_block=True,projection_word=True)
    reference=NativeMetalLearningCircuit(cfg,**opts)
    c=ProfiledMetalLearningCircuit(cfg,**opts)
    first=reference.simulate(drive[:16],modulator=signal[:16]).final_state
    state=HeterogeneousCircuitState.from_sections(first.to_sections(cfg),cfg,expected_logical_step=16)
    expected=reference.simulate(drive[16:],initial_state=state,modulator=signal[16:])
    supported,_=event_interval_available()
    library=c._library
    actual,r=c.profile_simulate(drive[16:],initial_state=state,modulator=signal[16:],event_enabled=supported)
    exact(cfg,expected,actual)
    assert c._library is library and c._boundary_probe is None
    assert c.native_steps==16 and c.native_chunk_calls==1 and c.last_native_dispatches==51
    assert set(r["wall_ms"])==set(PHASES) and r["profiled_public_ms"]>0
    assert r["mps_event_stream_ms"] is None or r["mps_event_stream_ms"]>0
    exact(cfg,expected,c.simulate(drive[16:],initial_state=state,modulator=signal[16:]))
