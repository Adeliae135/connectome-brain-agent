"""Generated structural fixtures, pinned evidence and optional actual CPU compiler."""
from dataclasses import replace
import json
from pathlib import Path
from unittest.mock import patch

import pytest

from core.anatomy import biological_circuit as b
from data.microconnectome import h01_anatomical_intake as h


def test_exact_source_and_public_topology_pin(tmp_path):
    r=h.load_verified_report()
    assert r["coverage"]["segments"]==15
    assert r["coverage"]["strict_raw_centroid_and_index_pairs"]==9
    bad=tmp_path/"wrong.json"
    bad.write_text(json.dumps(r))
    with patch.object(h,"TOPOLOGY_REPORT",bad):
        with pytest.raises(ValueError,match="merged topology report differs"):
            h.load_verified_report()
    with patch.object(h,"SCHEMA_BLOB","0"*40):
        with pytest.raises(ValueError,match="frozen anatomy"):
            h.load_verified_report()


def fixture_pairs():
    # Completely invented for a unit test; never an empirical H01 graph.
    return {(0,1),(1,3)}, {(0,1)}


def test_structure_keeps_species_unknown_attributes_and_separate_evidence():
    broad,strict=fixture_pairs()
    a=h._private_spec(4,broad)
    z=h._private_spec(4,strict,strict_geometry=True)
    for spec,pairs,flag in ((a,broad,False),(z,strict,True)):
        h.assert_private_structural_contract(spec,4,pairs,strict_geometry=flag)
        assert all(p.species is b.Species.HUMAN and p.cell_class=="segmentation_vertex"
                   and p.polarity is b.CellPolarity.UNKNOWN and p.cortical_layer is None for p in spec.populations)
        assert len(spec.regions)==1 and spec.regions[0].region_type=="partial_cortical_sample"
        assert all(e.synapse_count is None and e.connection_probability is None and e.weight_nS is None
                   and e.delay_ms is None and e.synapse_class is None and e.receptor_class is None for e in spec.connections)
        assert all(e.evidence[0].evidence_class is b.EvidenceClass.DERIVED for e in spec.connections)
    assert len(a.connections)==2 and len(z.connections)==1 and len(z.connections[0].evidence)==2
    assert len(a.connections[0].evidence)==1
    assert {(e.pre_population_id,e.post_population_id) for e in z.connections} < {
        (e.pre_population_id,e.post_population_id) for e in a.connections}


def test_canonical_fingerprint_order_invariant_and_isolated_vertices():
    pairs,_=fixture_pairs()
    spec=h._private_spec(4,pairs)
    reordered=replace(spec,populations=spec.populations[::-1],connections=spec.connections[::-1])
    assert spec.fingerprint==reordered.fingerprint
    assert spec.fingerprint!=h._private_spec(4,{(1,3)}).fingerprint
    # Vertex 2 remains in the spec even though there is no verified edge.
    assert len(spec.populations)==4
    gate=h.summarize_arm(spec,4,pairs,strict_geometry=False)
    assert gate["readiness"]["status"]=="blocked_missing_physiology"
    assert gate["readiness"]["missing_edge_attributes"]=={
        "connection_probability":2,"weight_nS":2,"delay_ms":2,"presynaptic_polarity":2}
    assert gate["readiness"]["unknown_population_polarity"]==4
    assert gate["existing_compiler_refusal"]=="not_requested"
    assert "private-slot" not in json.dumps(gate)
    assert spec.fingerprint not in json.dumps(gate)


@pytest.mark.parametrize("attribute,value",[("synapse_count",1),("connection_probability",1.0),
                         ("weight_nS",1.0),("delay_ms",1.0),("synapse_class","excitatory"),
                         ("receptor_class","AMPA")])
def test_cannot_attribute_unqualified_physiology(attribute,value):
    pairs,_=fixture_pairs()
    spec=h._private_spec(4,pairs)
    changed=replace(spec,connections=(replace(spec.connections[0],**{attribute:value}),spec.connections[1]))
    with pytest.raises(ValueError,match="unqualified edge"):
        h.assert_private_structural_contract(changed,4,pairs,strict_geometry=False)


@pytest.mark.parametrize("attribute,value",[("polarity",b.CellPolarity.EXCITATORY),
                         ("cortical_area","V1"),("cortical_layer",b.CorticalLayer.L4),
                         ("cell_class","complete_pyramidal_cell")])
def test_cannot_assign_cell_or_region_semantics(attribute,value):
    pairs,_=fixture_pairs()
    spec=h._private_spec(4,pairs)
    changed=replace(spec,populations=(replace(spec.populations[0],**{attribute:value}),*spec.populations[1:]))
    with pytest.raises(ValueError,match="unqualified population"):
        h.assert_private_structural_contract(changed,4,pairs,strict_geometry=False)


def test_reject_false_area_region_and_new_edge():
    pairs,_=fixture_pairs()
    spec=h._private_spec(4,pairs)
    changed=replace(spec,regions=(replace(spec.regions[0],name="V1"),))
    with pytest.raises(ValueError,match="structural scope"):
        h.assert_private_structural_contract(changed,4,pairs,strict_geometry=False)
    with pytest.raises(ValueError,match="structural scope"):
        h.assert_private_structural_contract(h._private_spec(4,pairs|{(3,0)}),4,pairs,strict_geometry=False)


def test_cross_species_evidence_not_accepted():
    pairs,_=fixture_pairs()
    spec=h._private_spec(4,pairs)
    bad=replace(spec.connections[0].evidence[0],species=b.Species.MOUSE)
    with pytest.raises(b.BiologicalCircuitError,match="species mismatch"):
        replace(spec,connections=(replace(spec.connections[0],evidence=(bad,)),spec.connections[1]))


def synthetic_control(*,unknown=False):
    # Model assumptions only. This is not H01, not actual mouse anatomy,
    # and no assertion about empirical synaptic physiology.
    sp=b.Species.MOUSE
    region=b.BrainRegion("synthetic_only",sp,"Synthetic fixture only")
    evidence=(b.ConnectionEvidence(b.EvidenceClass.MODEL_ASSUMPTION,sp,"Numerical test fixture only; no measured anatomy."),)
    a=b.CellPopulation("a",sp,region.region_id,"synthetic_excitatory",
                       b.CellPolarity.UNKNOWN if unknown else b.CellPolarity.EXCITATORY,evidence=evidence)
    z=b.CellPopulation("z",sp,region.region_id,"synthetic_inhibitory",b.CellPolarity.INHIBITORY,evidence=evidence)
    edges=(b.CircuitConnection("synthetic_a_z","a","z",evidence,connection_probability=1.,weight_nS=.5,delay_ms=1.),
           b.CircuitConnection("synthetic_z_a","z","a",evidence,connection_probability=1.,weight_nS=.25,delay_ms=2.))
    return b.BiologicalCircuitSpec("synthetic_only",sp,(region,),(a,z),edges)


def test_positive_gate_is_synthetic_not_a_biological_claim():
    a=synthetic_control()
    gate=h.readiness(a)
    assert gate["status"]=="explicit_parameters_present_not_activated"
    assert not any(gate["missing_edge_attributes"].values())
    assert all(e.evidence[0].evidence_class is b.EvidenceClass.MODEL_ASSUMPTION for e in a.connections)
    assert h.readiness(synthetic_control(unknown=True))["status"]=="blocked_missing_physiology"


def test_original_compiler_refusal_and_actual_synthetic_positive_control():
    torch=pytest.importorskip("torch",reason="original CPU compiler requires torch; standard architecture CI installs it")
    from core.anatomy.biological_circuit_compiler import compile_biological_circuit,CircuitCompilationError
    pairs,strict=fixture_pairs()
    # Generated anonymous pair fixtures only; no real H01 links fabricated.
    for p,flag in ((pairs,False),(strict,True)):
        assert h.compiler_refusal(h._private_spec(4,p,strict_geometry=flag))=="refused_missing_connection_probability"
    # Demonstrate the unchanged compiler independently rejects unknown sign
    # even if the entirely synthetic positive-control numeric fields are set.
    with pytest.raises(CircuitCompilationError,match="presynaptic polarity is unknown"):
        compile_biological_circuit(synthetic_control(unknown=True),population_sizes={"a":1,"z":1},random_seed=0)
    a=synthetic_control()
    result=compile_biological_circuit(a,population_sizes={"a":1,"z":1},random_seed=0)
    assert result.connectivity.edge_count==2
    assert int(result.connectivity.is_inhibitory.sum())==1
    assert torch.allclose(result.edge_delays_ms,torch.tensor([1.,2.]))
    assert result.source_fingerprint==a.fingerprint
    assert all(ev[0].evidence_class is b.EvidenceClass.MODEL_ASSUMPTION for ev in result.edge_evidence)


def test_optional_compiler_unavailable_is_not_a_pass():
    with patch.object(h.importlib.util,"find_spec",return_value=None):
        spec=h._private_spec(4,{(0,1)})
        assert h.compiler_refusal(spec)=="not_run_torch_unavailable"


def test_replay_must_match_both_merged_proofs(tmp_path):
    counts={"relationship_coverage":{"present":27,"index_entry_absent":2,"unavailable":1}}
    known={(0,1):1}
    with patch.object(h.topology,"replay",return_value=(3,known,set(),set(),set(),0,counts)):
        with pytest.raises(ValueError,match="does not reproduce"):
            h.replay_pinned((tmp_path,tmp_path),tmp_path,tmp_path,tmp_path,tmp_path)


def test_actual_pinned_intake_aggregate(tmp_path):
    import hashlib
    path=h.TOPOLOGY_REPORT.with_name("h01_anatomical_intake_summary.json")
    report=path.read_text(encoding="utf-8")
    assert hashlib.sha256(report.encode()).hexdigest()=="5bd04238556917e75854fff8260d0054f976bc0d6e21b6cee9efb58e699459b0"
    r=json.loads(report)
    assert r["base_commit"]==h.BASE_COMMIT and r["schema_git_blob"]==h.SCHEMA_BLOB
    assert r["compiler_git_blob"]==h.COMPILER_BLOB
    assert r["verified_topology_report_sha256"]==h.TOPOLOGY_REPORT_SHA256
    assert r["verified_source_reconciliation_sha256"]==h.topology.PROOF_SHA256
    assert r["coverage"]==h.load_verified_report()["coverage"]
    for key,n,d in (("cross_index_structural_spec",13,13),("strict_raw_centroid_structural_spec",9,18)):
        a=r[key]
        assert a["represented_segmentation_vertices"]==15
        assert a["represented_verified_directed_pairs"]==n
        assert a["derived_relationship_evidence_records"]==d
        assert a["canonical_fingerprint_order_invariant"]
        assert a["existing_compiler_refusal"]=="not_run_torch_unavailable"
        g=a["readiness"]
        assert g["status"]=="blocked_missing_physiology"
        assert all(x==n for x in g["missing_edge_attributes"].values())
        assert g["unqualified_synapse_counts"]==n
        assert g["unknown_population_polarity"]==g["unassigned_cortical_area"]==g["unassigned_cortical_layer"]==15
    assert not any(r["qualification"][k] for k in ("complete_cells","complete_network","model_promotion",
                   "physiological_parameters_assigned","runtime_activated","unknown_edges_filled"))
    assert "private-slot" not in report and "private-edge" not in report
    assert '"record_id"' not in report and '"fingerprint"' not in report
