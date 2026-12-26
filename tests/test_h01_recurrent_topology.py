"""Bounded synthetic fixtures and exact aggregate checks; no acquisition."""
import hashlib
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest

from data.microconnectome import h01_recurrent_topology as t


def test_merged_proof_identity_and_fail_closed(tmp_path):
    p=t.load_proof()
    assert p["relationship"]["observed_positive_directed_pairs"]==13
    assert p["geometry"]["all_raw_geometry_results"]["both_expected_indexes_exact_unique"]==9
    changed=tmp_path/"wrong.json"
    changed.write_text(json.dumps(p))
    with patch.object(t,"PROOF",changed):
        with pytest.raises(ValueError,match="merged proof differs"):
            t.load_proof()


def test_chain_has_walks_but_not_recurrence():
    r=t.propagate(3,{(0,1),(1,2)},steps=6)
    assert r["pulse_count_by_step_all_starts"]==[2,1,0,0,0,0]
    assert r["total_pulse_events_over_horizon"]==3
    assert r["reachable_ordered_pairs"]==3
    assert r["vertices_on_observed_directed_cycles"]==0
    assert r["starts_with_nonzero_step_n"]==r["starts_with_nonzero_final_step"]==0
    assert r["reference_boolean_checks"]==54 and r["reference_mismatches"]==0


def test_cycle_tail_and_disconnected_graph():
    # 2 reaches the 0-1 cycle; 3 lies downstream from it, 4 disconnected.
    r=t.propagate(5,{(0,1),(1,0),(2,0),(1,3)},steps=10)
    assert r["cyclic_strong_components"]==1
    assert r["vertices_on_observed_directed_cycles"]==r["max_cyclic_component_size"]==2
    assert r["starts_reaching_an_observed_cycle"]==r["starts_with_nonzero_step_n"]==3
    assert r["starts_with_return_to_self_within_horizon"]==2
    assert r["starts_with_nonzero_final_step"]==3
    assert r["reference_mismatches"]==0


def test_self_loop_is_cycle_and_empty_arm_is_not():
    r=t.propagate(3,{(0,0),(1,0)},steps=6)
    assert r["cyclic_strong_components"]==r["vertices_on_observed_directed_cycles"]==1
    assert r["pulse_count_by_step_all_starts"]==[2]*6
    assert r["starts_with_return_to_self_within_horizon"]==1
    z=t.propagate(3,set(),steps=6)
    assert z["reachable_ordered_pairs"]==z["starts_reaching_an_observed_cycle"]==0
    assert z["pulse_count_by_step_all_starts"]==[0]*6


def test_merge_paths_binary_not_weighted_or_persistent():
    r=t.propagate(4,{(0,1),(0,2),(1,3),(2,3)},steps=4)
    assert r["pulse_count_by_step_all_starts"]==[4,1,0,0]
    assert r["reachable_ordered_pairs"]==5 and r["max_first_positive_walk_length_within_horizon"]==2
    # A returned pulse, not total previous activity, is what matters.


def test_degenerate_random_small_graphs_reference_agrees():
    rng=np.random.default_rng(20261226)
    for n in range(2,9):
        for _ in range(5):
            edges={(int(i),int(j)) for i,j in np.argwhere(rng.random((n,n))<.25)}
            r=t.propagate(n,edges,steps=2*n)
            assert r["reference_mismatches"]==0
            assert r["starts_with_nonzero_final_step"]==r["starts_reaching_an_observed_cycle"]


def test_unknown_and_discrepant_pairs_stay_separate():
    k={(0,1):2,(1,2):3}
    unknown={(2,0)}
    discrep={(0,2)}
    r=t.validate_partition(3,k,unknown,discrep,{(0,1)},1)
    assert r["observable_other_without_verified_intersection"]==5
    assert r["unavailable_pairs"]==r["raw_export_discrepant_observable_pairs"]==1
    assert r["index_positive_without_strict_raw_centroid_pair"]==1
    assert r["cross_index_matched_annotation_ids"]==5
    for u,d,s in [(set(k),discrep,{(0,1)}),(unknown,unknown,{(0,1)}),
                   (unknown,discrep,{(2,0)})]:
        with pytest.raises(ValueError,match="overlap"):
            t.validate_partition(3,k,u,d,s,1)


def test_strict_only_unique_raw_geometry_exact_both_indexes():
    p,q=t.rec.KEYS
    a,b,c=(1.,)*6,(2.,)*6,(3.,)*6
    chunks={(0,p):{7:(a,1),8:(b,1),9:(c,1)},(1,q):{7:(a,1),8:(b,1)},
            (2,q):{9:(c,1)},(1,p):{10:(c,1)}}
    rows=[(0,1,a,2),(0,1,b,1),(0,1,b,1),(1,2,c,1)]
    # Different source/display code is not a physiological sign; only exact
    # centroid and ID identity in the expected two indexes selects the edge.
    assert t.strict_geometry_rows(rows,chunks,{(0,1):2,(0,2):1})==({(0,1)},1)
    assert t.strict_geometry_rows([(0,1,None,1)],chunks,{(0,1):2})==(set(),0)


def test_scope_and_no_raw_identifiers_in_report(tmp_path):
    edges={(i,i+1):3 if i<9 else 2 for i in range(13)}
    # 9 x 3 + 4 x 2 = 35, no source pair or identifier in the public report.
    strict=set(list(edges)[:9])
    unknown={(14,j) for j in range(15)}
    discrep={(0,2),(1,3),(2,4)}
    counts={"relationship_coverage":{"present":27,"index_entry_absent":2,"unavailable":1}}
    with patch.object(t,"replay",return_value=(15,edges,unknown,discrep,strict,9,counts)):
        r=t.run((tmp_path,tmp_path),tmp_path,tmp_path,tmp_path,tmp_path)
    assert r["coverage"]["cross_index_positive_pairs"]==13
    assert r["cross_index_relationships_only"]["edges"]==13
    assert r["strict_raw_centroid_and_index_corroboration"]["edges"]==9
    assert r["qualification"]["physiological_sign_or_weight_qualified"] is False
    assert r["qualification"]["complete_network"] is False
    assert r["qualification"]["model_promotion"] is False
    flat=json.dumps(r)
    assert "vertex_slot" not in flat and "annotation_id\" " not in flat and "source_receipts_replayed" in flat


def test_bounds_and_reference_not_disabled():
    for n,edges,steps in [(1,set(),2),(3,{(0,3)},2),(3,set(),0),(3,set(),129)]:
        with pytest.raises(ValueError):
            t.propagate(n,edges,steps)
    with patch.object(t,"connected_components",return_value=(3,np.arange(3))):
        with pytest.raises(ValueError,match="cycle reference"):
            t.propagate(3,{(0,1),(1,0)},steps=6)


def test_one_pass_matches_exact_prior_readers_on_generated_avro(tmp_path):
    fastavro=pytest.importorskip("fastavro")
    # Generated data only, with selected and nonselected endpoints, nullable
    # segmentation IDs and geometry, and distinct site IDs.
    schema={"type":"record","name":"FixtureRow","fields":[
        {"name":"pre_synaptic_site","type":{"type":"record","name":"FixtureSite","fields":[
            {"name":"id","type":"long"},{"name":"neuron_id","type":["null","long"]},
            {"name":"centroid","type":["null",{"type":"record","name":"FixtureCentroid","fields":[
                {"name":k,"type":"long"} for k in "xyz"]}]}]}},
        {"name":"post_synaptic_partner","type":"FixtureSite"},{"name":"type","type":"int"}]}
    rows=[]
    for i,(u,v) in enumerate(((11,22),(22,11),(33,22),(None,11),(11,None))):
        rows.append({"pre_synaptic_site":{"id":i+1,"neuron_id":u,
                                         "centroid":{"x":i+10,"y":i+20,"z":i+30}},
                     "post_synaptic_partner":{"id":i+11,"neuron_id":v,
                                              "centroid":None if i==1 else {"x":i+40,"y":i+50,"z":i+60}},
                     "type":i%2+1})
    f=tmp_path/"fixture.avro"
    with f.open("wb") as out:
        fastavro.writer(out,schema,rows)
    raw=f.read_bytes()
    pin={"size":len(raw),"sha256":hashlib.sha256(raw).hexdigest(),"records":len(rows)}
    hint=[11,22]
    original,_=t.rec.read_sites(f,pin)
    with patch.object(t.rec,"PINS",[pin]):
        expected=t.rec.extract_rows([f],hint)
    actual,geometry=t.read_with_geometry(f,pin,hint)
    assert np.array_equal(original,actual)
    assert geometry==expected
    assert len(geometry)==2 and geometry[1][2] is None
    with pytest.raises(ValueError,match="raw hash"):
        t.read_with_geometry(f,{**pin,"sha256":"0"*64},hint)
    with pytest.raises(ValueError,match="raw row count"):
        t.read_with_geometry(f,{**pin,"records":6},hint)


def test_private_hint_cannot_change_reselected_component(tmp_path):
    hint=list(range(1,16))
    (tmp_path/"target-local.json").write_text(json.dumps({"vertices":hint}))
    with patch.object(t,"read_with_geometry",return_value=(np.zeros((2,4),dtype=np.int64),[])),\
         patch.object(t.rec,"load_somas",return_value=({},None)),\
         patch.object(t.rec,"select_component",return_value=(hint[::-1],{})),\
         patch.object(t.rec,"read_relationships",side_effect=AssertionError("must not use changed slots")):
        with pytest.raises(ValueError,match="recomputed component differs"):
            t.replay((tmp_path,tmp_path),tmp_path,tmp_path,tmp_path,tmp_path)


def test_actual_pinned_aggregate_not_a_recurrent_or_biological_claim():
    path=t.PROOF.with_name("h01_recurrent_topology_summary.json")
    contents=path.read_text(encoding="utf-8")
    assert hashlib.sha256(contents.encode()).hexdigest()=="0002f36ebb62f844efc661f4407ce548d385f8d2c668fa0af754224e51c29407"
    r=json.loads(contents)
    c=r["coverage"]
    assert (c["segments"],c["ordered_pairs"],c["cross_index_positive_pairs"],c["cross_index_matched_annotation_ids"])==(15,225,13,35)
    assert (c["strict_raw_centroid_and_index_pairs"],c["strict_raw_centroid_matched_ids"])==(9,9)
    assert c["unavailable_pairs"]==15 and c["raw_export_discrepant_observable_pairs"]==3
    assert sum(c[k] for k in ("cross_index_positive_pairs","unavailable_pairs",
                              "raw_export_discrepant_observable_pairs",
                              "observable_other_without_verified_intersection"))==225
    a=r["cross_index_relationships_only"]
    b=r["strict_raw_centroid_and_index_corroboration"]
    assert a["pulse_count_by_step_all_starts"]==[13,1]+[0]*28
    assert b["pulse_count_by_step_all_starts"]==[9]+[0]*29
    assert (a["reachable_ordered_pairs"],b["reachable_ordered_pairs"])==(14,9)
    for arm in (a,b):
        assert arm["reference_boolean_checks"]==6750 and arm["reference_mismatches"]==0
        assert not arm["cyclic_strong_components"] and not arm["starts_reaching_an_observed_cycle"]
        assert not arm["starts_with_nonzero_step_n"] and not arm["starts_with_return_to_self_within_horizon"]
    assert r["source_reconciliation_sha256"]==t.PROOF_SHA256
    assert r["source_receipts_replayed"]=={"present":27,"index_entry_absent":2,"unavailable":1}
    assert all(r["qualification"][k] is False for k in ("complete_network",
               "physiological_sign_or_weight_qualified","anatomical_missingness_imputed","model_promotion"))
    assert "vertex_slot" not in contents and "geometry" not in contents
