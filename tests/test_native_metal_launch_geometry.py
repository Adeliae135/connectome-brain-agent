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

@pytest.mark.parametrize("n,steps,chunk,required,state",[
    (4096,2048,1024,3355443200,217088),
    (131072,1024,512,5806498816,6946816),
])
def test_scale_screen_retains_previous_gates(n,steps,chunk,required,state):
    from evaluation.native_metal_launch_geometry import screen_spec,screen_plan,sample_orders
    assert screen_spec(n,True)==(steps,chunk,("base","edge512"))
    p=screen_plan(n,True)
    assert p["required_bytes"]==required and p["native_state_elements"]==state
    assert p["native_state_limit"]==10_000_000 and p["state_allowed"]
    assert sample_orders(("base","edge512"))==[
        ["base","edge512"],["edge512","base"],["base","edge512"],
        ["edge512","base"],["base","edge512"]]

@pytest.mark.parametrize("n,scale",[(65536,True),(131072,False),(262144,True),(True,True),(0,False)])
def test_scale_screen_rejects_unbounded_conditions(n,scale):
    from evaluation.native_metal_launch_geometry import screen_spec
    with pytest.raises(ValueError):screen_spec(n,scale)

def archived_geometry():
    import json
    from pathlib import Path
    return json.loads((Path(__file__).resolve().parents[1]/"evaluation/results/circleci_m4pro_launch_geometry.json").read_text())

def test_archived_actual_geometry_report():
    from evaluation.native_metal_launch_geometry import validate_report
    import hashlib
    from pathlib import Path
    root=Path(__file__).resolve().parents[1]/"evaluation/results"
    for filename,expected in (
        ("circleci_m4pro_launch_geometry.json","60806ed505eb4b9babaccc72999794133f10c272269ff5248f885b42e50d5a03"),
        ("circleci_m4pro_launch_geometry_manifest.json","17629c1857e0694f771fe2158d325c597fe2f2d2b23b48da7161f12047b91a1d"),
    ):
        assert hashlib.sha256((root/filename).read_bytes()).hexdigest()==expected
    d=archived_geometry()
    validate_report(d,65536)
    assert d["selection"]["selected"]=="edge512"
    assert all(x["spikes"]==29126 for x in d["threshold"].values())

@pytest.mark.parametrize("n",[4096,131072])
@pytest.mark.parametrize("slower",[False,True])
def test_scale_report_contract_requires_both_independent_checks(n,slower):
    # Construct a synthetic *schema fixture*, not performance evidence.
    import statistics,copy
    from evaluation.native_metal_launch_geometry import (screen_spec,screen_plan,screen_kind,
        sample_orders,validate_report,paired_selection)
    from evaluation.native_metal_combined_scale import expected_calls
    steps,chunk,names=screen_spec(n,True)
    d=archived_geometry();d["benchmark_kind"]=screen_kind(True)
    d["condition"].update(neurons=n,edges=n*16,steps=steps,chunk=chunk)
    d["preflight"].update(screen_plan(n,True))
    d["input_exact"]={"drive_positions":n*steps,"reward_positions":steps,"positive":steps//16,"negative":steps//16}
    for field in ("geometries","exact_native","timing","native_calls"):
        d[field]={k:d[field][k] for k in names}
    for k in names:
        d["exact_native"][k].update(spike_positions=n*steps,analog_positions=4*n*steps,native_calls=expected_calls(steps,chunk,1))
        values=[1.0]*5 if k=="base" else [1.1 if slower else 0.9]*5
        median=statistics.median(values)
        d["timing"][k]=dict(samples_seconds=values,median_seconds=median,steps_s=steps/median,neuron_steps_s=n*steps/median)
        d["native_calls"][k]=expected_calls(steps,chunk,6)
        d["threshold"][k]["spikes"]={4096:1820,131072:58252}[n]
        d["independent_parity"][k].update(compared_spike_positions=n*steps,compared_analog_positions=4*n*steps,
            native_chunks=steps//chunk,reference_tiles=steps//64,max_native_trace_bytes=n*chunk*17,
            max_reference_trace_bytes=n*64*17,max_simultaneous_trace_bytes=n*(chunk+64)*17)
    d["sample_orders"]=sample_orders(names);d["paired"],d["selection"]=paired_selection(d["timing"],names)
    validate_report(d,n,True)
    assert d["selection"]["selected"]==("base" if slower else "edge512")
    for field in ("independent_parity","threshold","exact_native"):
        bad=copy.deepcopy(d);del bad[field]["edge512"]
        with pytest.raises(AssertionError):validate_report(bad,n,True)
    bad=copy.deepcopy(d);bad["preflight"]["required_bytes"]-=1
    with pytest.raises(AssertionError):validate_report(bad,n,True)
    bad=copy.deepcopy(d);bad["native_calls"]["edge512"]["steps"]-=steps
    with pytest.raises(AssertionError):validate_report(bad,n,True)
