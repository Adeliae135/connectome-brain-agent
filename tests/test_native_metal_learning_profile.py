import os
import pytest
import torch
from evaluation.native_metal_learning_profile import StageProbe,expected_probe_counts,finite_samples,probe,event_interval_available,marker_control,STAGES,PROBE
from evaluation.native_metal_learning_chunk import NativeMetalLearningCircuit
from evaluation.heterogeneous_learning_benchmark import learning_workload,condition
from core.heterogeneous_adex_circuit import HeterogeneousCircuitState

def test_proxy_calls_exactly_once(monkeypatch):
    seen=[]
    class Lib:
        def integrate_step(self,x):seen.append(("integrate",x));return x+1
        def emit_project(self,x):seen.append(("emit",x));return x+2
    monkeypatch.setattr(torch.mps,"synchronize",lambda:None)
    p=StageProbe(Lib(),"emit_project","synchronized_wall")
    assert p.integrate_step(3)==4 and p.emit_project(5)==7
    assert seen==[("integrate",3),("emit",5)]
    assert dict(p.calls)=={"integrate_step":1,"emit_project":1}
    assert len(p.values())==1
    assert sum(expected_probe_counts().values())==101
    for x in ([],[-1.],[float("nan")],[float("inf")]):
        with pytest.raises(RuntimeError,match="invalid stage time"):finite_samples(x)
    with pytest.raises(ValueError,match="invalid diagnostic"):StageProbe(Lib(),"unknown","mps_event")

def test_actual_stage_probe_preserves_outputs():
    if os.environ.get("CONNECTOME_NATIVE_TEST_DEVICE")!="mps":pytest.skip("actual dedicated MPS job required")
    if not torch.backends.mps.is_available():pytest.fail("actual MPS unavailable")
    cfg,drive,reward,budget=learning_workload(4096,64,torch.device("mps"))
    cfg,signal=condition(cfg,reward,budget,"competitive")
    c=NativeMetalLearningCircuit(cfg,single_pass_projection=True,packed_edge_indices=True)
    first=c.simulate(drive[:PROBE],modulator=signal[:PROBE]).final_state
    state=HeterogeneousCircuitState.from_sections(first.to_sections(cfg),cfg,expected_logical_step=PROBE)
    ok,_=event_interval_available();mode="mps_event" if ok else "synchronized_wall"
    assert len(marker_control(mode))==16
    original=c._library
    result=probe(cfg,c,drive[PROBE:],signal[PROBE:],state,mode)
    assert c._library is original and result["exact_output"]==result["restored_checkpoint"]=="passed"
    assert set(result["stages"])==set(STAGES)
    assert {k:v["calls_per_probe"] for k,v in result["stages"].items()}==expected_probe_counts()
