"""Public backend dispatch, preserved contracts, and pinned measured evidence."""
import hashlib
import json
import os
from pathlib import Path
from dataclasses import replace
import pytest
import torch

from core.learning_execution import metal_edge_group_size, prepare_learning_circuit
from core.prepared_heterogeneous_circuit import PreparedLearningCircuit
from core.heterogeneous_adex_circuit import HeterogeneousCircuitState
from evaluation.heterogeneous_learning_benchmark import learning_workload, condition, _check_prepared
from evaluation.heterogeneous_circuit_benchmark import _assert_sections
from evaluation.native_metal_learning_chunk import NativeMetalLearningCircuit
from evaluation.native_metal_vector_output import exact_signed, validate_report


@pytest.mark.parametrize("n,edges,competitive,measured,expected", [
    (4096,65536,True,True,512),(65536,1048576,True,True,512),
    (131072,2097152,True,True,256),(4096,65535,True,True,256),
    (65536,1048576,False,True,256),(65536,1048576,True,False,256),
    (65,1040,True,True,256),(4096,0,True,True,256),
])
def test_geometry_policy(n,edges,competitive,measured,expected):
    assert metal_edge_group_size(n,edges,competitive,measured=measured)==expected


@pytest.mark.parametrize("n,edges,competitive,measured",[
    (True,16,True,True),(0,0,True,True),(16,-1,True,True),
    (16,2.0,True,True),(16,16,1,True),(16,16,True,1),
])
def test_reject_bad_geometry_policy(n,edges,competitive,measured):
    with pytest.raises((ValueError,TypeError)):
        metal_edge_group_size(n,edges,competitive,measured=measured)


def test_default_cpu_and_no_silent_fallback():
    cfg,drive,signal,budget=learning_workload(65,17,torch.device("cpu"))
    cfg,signal=condition(cfg,signal,budget,"competitive")
    a=prepare_learning_circuit(cfg)
    assert type(a) is PreparedLearningCircuit
    b=PreparedLearningCircuit(cfg)
    exact_signed(cfg,a.simulate(drive,modulator=signal),b.simulate(drive,modulator=signal))
    for profile in ("metal-packed","metal-measured","metal-dictionary"):
        with pytest.raises(ValueError,match="actual MPS required"):
            prepare_learning_circuit(cfg,profile=profile)
    for profile in (None,"auto","cuda",True):
        with pytest.raises(ValueError,match="unknown prepared learning profile"):
            prepare_learning_circuit(cfg,profile=profile)
    with pytest.raises(TypeError):prepare_learning_circuit(cfg,skip_zero_reward=1)


def test_archived_vector_measurement():
    root=Path(__file__).resolve().parents[1]/"evaluation/results"
    files={
        "circleci_m4pro_vector_output.json":"39060acb6e66854a7c9b84ac9370f528c1f4a994b6520b0ec4642ce5c7b6557c",
        "circleci_m4pro_vector_output_manifest.json":"0334a81a94323b64432fa3bfdedabf5c050aebda6b7b76fc3a8f66ef000b97a7",
    }
    for name,digest in files.items():assert hashlib.sha256((root/name).read_bytes()).hexdigest()==digest
    report=json.loads((root/"circleci_m4pro_vector_output.json").read_text())
    validate_report(report,65536)
    assert report["selection"]["selected"]=="base" and not report["selection"]["qualified"]
    manifest=json.loads((root/"circleci_m4pro_vector_output_manifest.json").read_text())
    assert manifest["source_head"]=="8c6ea9c0412f821605b909436c35617361afe80e"
    assert manifest["source_tree"]=="fd1cc0134d12a9aa2c6713441ef5fe204662325d"
    assert manifest["circle_build_num"]=="11"


@pytest.fixture
def mps():
    if os.environ.get("CONNECTOME_NATIVE_TEST_DEVICE")!="mps":pytest.skip("actual Metal required")
    if not torch.backends.mps.is_available():pytest.fail("actual MPS unavailable")
    return torch.device("mps")


@pytest.mark.parametrize("n,mode,expected",[
    (4096,"competitive",512),(65536,"competitive",512),
    (4096,"pair",256),(4096,"reward",256),(65,"competitive",256),
])
def test_actual_public_profiles(mps,n,mode,expected):
    cfg,drive,signal,budget=learning_workload(n,25,mps)
    cfg,signal=condition(cfg,signal,budget,mode)
    a=prepare_learning_circuit(cfg,profile="metal-packed")
    b=prepare_learning_circuit(cfg,profile="metal-measured")
    assert isinstance(a,NativeMetalLearningCircuit) and isinstance(b,NativeMetalLearningCircuit)
    assert a._edge_group_size==256 and b._edge_group_size==expected
    assert not a._vector_output and not b._vector_output
    ref=prepare_learning_circuit(cfg)
    first=a.simulate(drive[:9],modulator=None if signal is None else signal[:9])
    checkpoint=HeterogeneousCircuitState.from_sections(first.final_state.to_sections(cfg),cfg,expected_logical_step=9)
    before=checkpoint.to_sections(cfg)
    x=drive[9:];r=None if signal is None else signal[9:]
    u=a.simulate(x,initial_state=checkpoint,modulator=r)
    v=b.simulate(x,initial_state=checkpoint,modulator=r)
    exact_signed(cfg,u,v)
    truth=ref.simulate(x,initial_state=checkpoint,modulator=r)
    _check_prepared(truth,v,cfg)
    assert v.spikes.numel()==x.numel() and a.native_steps==25 and b.native_steps==16
    for field in ("voltage_mV","adaptation_pA","excitatory_current_pA","inhibitory_current_pA"):
        assert getattr(v,field).shape==x.shape and getattr(v,field).is_contiguous()
    _assert_sections(before,checkpoint.to_sections(cfg),rtol=0,atol=0)
    restored=HeterogeneousCircuitState.from_sections(v.final_state.to_sections(cfg),cfg,expected_logical_step=25)
    r2=None if signal is None else signal[:3]
    exact_signed(cfg,a.simulate(drive[:3],initial_state=restored,modulator=r2),
                 b.simulate(drive[:3],initial_state=restored,modulator=r2))


def test_dictionary_profile_rejects_noncompetitive_before_native():
    cfg,drive,signal,budget=learning_workload(65,17,torch.device("cpu"))
    for mode in ("pair","reward"):
        work,_=condition(cfg,signal,budget,mode)
        with pytest.raises(ValueError,match="requires competitive learning"):
            prepare_learning_circuit(work,profile="metal-dictionary")


def test_actual_public_dictionary_profile(mps):
    from evaluation.native_metal_large_sparse import create_sparse_workload
    from evaluation.native_metal_streamed_drive import make_chunk
    from evaluation.native_metal_tiled_validation import cpu_sections,assert_exact_sections
    cfg,base=create_sparse_workload(4096,mps)
    a=prepare_learning_circuit(cfg,profile="metal-packed")
    b=prepare_learning_circuit(cfg,profile="metal-dictionary")
    assert b._edge_group_size==256 and b._compact_neuron_parameters
    assert not b._conditional_projection_store
    assert len(b._intrinsic_table_tensors)==2 and not a._compact_neuron_parameters
    # Default and prior profiles remain unchanged.
    assert type(prepare_learning_circuit(cfg)) is PreparedLearningCircuit
    assert not prepare_learning_circuit(cfg,profile="metal-measured")._compact_neuron_parameters
    x,r=make_chunk(base,0,33,mps)
    old=a.simulate(x,modulator=r);new=b.simulate(x,modulator=r)
    exact_signed(cfg,old,new)
    assert_exact_sections(cpu_sections(old.final_state.to_sections(cfg)),cpu_sections(new.final_state.to_sections(cfg)))
    _check_prepared(prepare_learning_circuit(cfg).simulate(x,modulator=r),new,cfg)
    st=a.simulate(x[:9],modulator=r[:9]).final_state
    restored=HeterogeneousCircuitState.from_sections(st.to_sections(cfg),cfg,expected_logical_step=9)
    u=a.simulate(x[9:],initial_state=restored,modulator=r[9:])
    v=b.simulate(x[9:],initial_state=restored,modulator=r[9:])
    exact_signed(cfg,u,v)
    assert_exact_sections(cpu_sections(u.final_state.to_sections(cfg)),cpu_sections(v.final_state.to_sections(cfg)))
