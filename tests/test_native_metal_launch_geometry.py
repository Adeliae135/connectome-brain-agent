import os
import pytest
import torch
from core.heterogeneous_adex_circuit import HeterogeneousCircuitState
from evaluation.native_metal_launch_geometry import (
    GEOMETRIES,GeometryLibrary,group_geometry,paired_selection
)
from evaluation.native_metal_learning_chunk import NativeMetalLearningCircuit
from evaluation.native_metal_learning_profile import exact
from evaluation.native_metal_combined_scale import COMMON
from evaluation.heterogeneous_learning_benchmark import learning_workload,condition

@pytest.mark.parametrize("name,grid,original,variant,want",[
 ("update_edge",[1048576,1,1],[256,1,1],"edge128",[128,1,1]),
 ("update_edge",[1048576,1,1],[256,1,1],"edge512",[512,1,1]),
 ("integrate_step",[65536,1,1],[128,1,1],"neuron64",[64,1,1]),
 ("emit_project",[65536,1,1],[128,1,1],"neuron256",[256,1,1]),
 ("finish_post_history",[65,1,1],[65,1,1],"neuron256",[65,1,1]),
 ("apply_budget",[65,1,1],[65,1,1],"neuron64",[64,1,1]),
])
def test_group_geometry(name,grid,original,variant,want):
    assert group_geometry(name,grid,original,variant)==want

@pytest.mark.parametrize("name,grid,original,variant",[
 ("unknown",[65,1,1],[65,1,1],"base"),
 ("update_edge",[0,1,1],[0,1,1],"base"),
 ("update_edge",[1024,2,1],[256,1,1],"base"),
 ("update_edge",[1024,1,1],[128,1,1],"base"),
 ("update_edge",[1024,1,1],[256,1,1],"edge1024"),
])
def test_invalid_group_geometry(name,grid,original,variant):
    with pytest.raises(ValueError):group_geometry(name,grid,original,variant)

def test_exact_proxy_arguments_and_wrapper_cache():
    seen=[]
    class Lib:
        def update_edge(self,*args,**kwargs):seen.append((args,kwargs));return 42
    lib=Lib();p=GeometryLibrary(lib,"edge512")
    callback=p.update_edge
    args=(1,2,3)
    assert callback(*args,threads=[1024,1,1],group_size=[256,1,1])==42
    assert p.update_edge is callback
    assert seen==[(args,{"threads":[1024,1,1],"group_size":[512,1,1]})]

def test_paired_selection_requires_material_repeatable_gain():
    import statistics
    def measure(values):
        return {"samples_seconds":values,"steps_s":2048/statistics.median(values)}
    t={k:measure([1.,1.,1.,1.,1.]) for k in GEOMETRIES}
    t["edge128"]=measure([.99,.99,.99,.99,.99])
    t["edge512"]=measure([.7,.7,1.2,1.2,1.2])
    assert paired_selection(t)[1]["selected"]=="base"
    t["neuron64"]=measure([.90,.91,.90,.90,.90])
    t["neuron256"]=measure([.95,.95,.95,.95,.95])
    pairs,result=paired_selection(t)
    assert result["selected"]=="neuron64" and result["qualified"] and pairs["neuron64"]["faster_pairs"]==5

@pytest.mark.parametrize("variant",list(GEOMETRIES))
def test_actual_geometry_restored_exact(variant):
    if os.environ.get("CONNECTOME_NATIVE_TEST_DEVICE")!="mps":
        pytest.skip("actual dedicated MPS job required")
    if not torch.backends.mps.is_available():pytest.fail("actual MPS unavailable")
    cfg,drive,reward,budget=learning_workload(257,32,torch.device("mps"))
    cfg,signal=condition(cfg,reward,budget,"competitive")
    c=NativeMetalLearningCircuit(cfg,target_block=True,projection_word=True,**COMMON)
    state=c.simulate(drive[:16],modulator=signal[:16]).final_state
    state=HeterogeneousCircuitState.from_sections(state.to_sections(cfg),cfg,expected_logical_step=16)
    expected=c.simulate(drive[16:],initial_state=state,modulator=signal[16:])
    original=c._library
    c._library=GeometryLibrary(original,variant)
    try:
        actual=c.simulate(drive[16:],initial_state=state,modulator=signal[16:])
        exact(cfg,expected,actual)
        assert c.last_native_dispatches==51
    finally:c._library=original
    exact(cfg,expected,c.simulate(drive[16:],initial_state=state,modulator=signal[16:]))
