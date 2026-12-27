"""Synthetic matching, score-gate and pinned aggregate checks; no source IO."""
from pathlib import Path
import json
import math
from unittest.mock import patch

import pytest

from evaluation import flywire_topology_control as f


def graph_fixture():
    # Generated graph only, 4 driven sources and 2 fixed readout targets.
    rows=[[0,1,1,1,1],[1,4,2,1,2],[2,3,1,1,1],[3,5,2,1,2]]
    groups,readout=f.context.stimuli(6,rows)
    return rows,groups,readout


def test_generated_same_count_sign_swap_preserves_exact_readout_and_profiles():
    a,g,r=graph_fixture()
    with patch.object(f,"ATTEMPTS",1),patch.object(f,"MIN_ACCEPTED",1):
        b,d=f.rewire(6,a,g,r,271)
    assert b!=a
    assert d["qualified"] and d["accepted_swaps"]==1
    assert d["changed_fraction"]==1.
    assert f.edge_profiles(a)==f.edge_profiles(b)
    assert f.incident(a,set(r))==f.incident(b,set(r))
    assert f.context.stimuli(6,b)==(g,r)
    assert not any(x[0]==x[1] for x in b)
    assert a==graph_fixture()[0]


def test_incorrectly_rewired_readout_or_count_is_rejected():
    a,g,r=graph_fixture()
    bad=[[0,1,1,1,1],[1,5,2,1,2],[2,3,1,1,1],[3,4,2,1,2]]
    assert f.edge_profiles(a)==f.edge_profiles(bad)
    assert not f.match_graph(6,a,bad,g,r)
    bad=[row.copy() for row in a]
    bad[0][2]=2;bad[0][4]=2
    assert not f.match_graph(6,a,bad,g,r)


def test_no_feasible_swap_remains_unqualified():
    a,g,r=graph_fixture()
    with patch.object(f,"ATTEMPTS",2):
        b,d=f.rewire(6,a,g,r,271)
    assert b==a and d["accepted_swaps"]==2 and not d["qualified"]


def test_new_jitter_schedule_reproducible_split_ranges_and_identity():
    splits=f.protocol()
    assert splits==f.protocol()
    assert {k:len(v) for k,v in splits.items()}=={"train":15,"validation":6,"test":12}
    signatures=[]
    for definition in f.timing.SPLITS:
        name,orders,_,old_seed,lo,hi=definition
        assert all(len(s)==len(j)==12 and all(lo<=x<hi for x in j) for s,j in splits[name])
        assert old_seed not in f.JITTER_SEEDS
        signatures.append({s for s,j in splits[name]})
    assert not any(a&b for i,a in enumerate(signatures) for b in signatures[i+1:])


def test_marginal_brier_counts_unseen_target_as_error():
    # One seen class contributes .5; unseen class contributes 1.5.
    prior={(0,):1,(1,):1}
    eps=[{"patterns":[(0,),(0,),(0,),(2,)]}]
    assert math.isclose(f.marginal_brier(prior,eps),1.)


def test_decision_requires_nondegenerate_each_and_margin_and_acceptance():
    design={"structural_controls_qualified":True}
    source={"nondegenerate":True,"selected_brier_skill":.11,"heldout_acceptance_qualified":True}
    controls=[{"nondegenerate":True,"selected_brier_skill":.05} for _ in f.CONTROL_SEEDS]
    assert f.decision(design,[source,*controls])=="exploratory_topology_advantage_gate_met"
    assert f.decision(design,[{**source,"heldout_acceptance_qualified":False},*controls])=="topology_advantage_not_established"
    controls[0]["selected_brier_skill"]=.11
    assert f.decision(design,[source,*controls])=="topology_advantage_not_established"
    controls[0]["nondegenerate"]=False
    assert f.decision(design,[source,*controls])=="insufficient_nondegenerate_controls"
    assert f.decision({"structural_controls_qualified":False},[])=="insufficient_matched_controls"


def test_checkpoint_design_mismatch_fails_before_any_dynamics(tmp_path):
    ck=tmp_path/"ck";ck.mkdir()
    (ck/"design.json").write_text('{"different":true}')
    design={"structural_controls_qualified":True}
    with patch.object(f,"verify_pins",return_value={"node_count":6}),\
         patch.object(f,"build_design",return_value=(design,[],[],[])),\
         patch.object(f,"simulate",side_effect=AssertionError("must not rerun")):
        with pytest.raises(ValueError,match="checkpoint design differs"):
            f.run(tmp_path,tmp_path,ck,tmp_path/"summary.json")


def test_checkpoint_arm_identity_mismatch_fails_before_any_dynamics(tmp_path):
    ck=tmp_path/"ck";ck.mkdir()
    design={"structural_controls_qualified":True}
    f.write_new(ck/"design.json",design)
    f.write_new(ck/"arm-0.json",{"binding":{},"result":{},"result_digest":f.digest({})})
    with patch.object(f,"verify_pins",return_value={"node_count":6}),\
         patch.object(f,"build_design",return_value=(design,[],[],[([],"different")])),\
         patch.object(f,"simulate",side_effect=AssertionError("must not rerun")):
        with pytest.raises(ValueError,match="checkpoint arm binding"):
            f.run(tmp_path,tmp_path,ck,tmp_path/"summary.json")


def test_pinned_actual_six_arm_negative_result_and_design():
    path=Path(f.__file__).parent/"results"
    dpath=path/"flywire_topology_control_design.json"
    rpath=path/"flywire_topology_control_summary.json"
    assert f.normalized_sha(dpath)=="25a08fe88920e695bcc542209f890e1881f3e7d8cb5ec66fd6c7e4e31353e950"
    assert f.normalized_sha(rpath)=="711826289c41a31843eff8f5f9b6762c959ac0cb11c8f17788117aca13145e58"
    d=json.loads(dpath.read_text());r=json.loads(rpath.read_text())
    assert d==r["design"] and f.digest(d)==r["design_digest"]
    assert d["structural_controls_qualified"] and d["all_graphs_distinct"]
    assert d["fixed_readout_incident_edges"]==155
    assert d["source_vertices"]==33 and d["source_pairs"]==190 and d["readout_vertices"]==3
    assert d["schedule_digest"]==f.digest(f.protocol())
    assert d["protocol_sha256"]==f.PROTOCOL_SHA and d["source_subset_sha256"]==f.lif.SUBSET_SHA
    assert d["source_code_blobs"]=={k:v[1] for k,v in f.SOURCE_BLOBS.items()}
    assert [x["seed"] for x in d["controls"]]==list(f.CONTROL_SEEDS)
    assert [x["changed_original_movable_pairs"] for x in d["controls"]]==[28,23,21,25,22]
    assert all(x["original_movable_pairs"]==35 and x["exact_degree_sign_count_incidence_match"]
               and x["qualified"] and x["accepted_swaps"]>=100 for x in d["controls"])
    assert len(r["arms"])==6 and all(a==r["arms"][0] for a in r["arms"])
    for a in r["arms"]:
        assert a["nondegenerate"] and a["dense_sparse_exact"] and a["training_state_frozen_exact"]
        assert not a["heldout_acceptance_qualified"]
        assert a["selected"]["scored_bins"]==120 and a["selected"]["correct"]==37
        assert a["selected"]["accepted"]==a["selected"]["accepted_correct"]==0
        assert a["test_active_bins"]==101 and a["test_minority_bins"]==62
        assert math.isclose(a["selected_brier_skill"],.08494685416030923,abs_tol=1e-12)
        assert math.isclose(a["selected"]["balanced_accuracy"],.36143879814478724,abs_tol=1e-12)
        assert a["compared_state_positions"]==3920400
    assert sum(a["compared_state_positions"] for a in r["arms"])==23522400
    assert r["decision"]==f.decision(d,r["arms"])=="topology_advantage_not_established"
    assert r["qualification"]["species"]=="Drosophila melanogaster"
    assert not any(r["qualification"][k] for k in ("measured_neural_activity","control_edges_are_anatomy",
                   "model_promotion","fully_randomized_control"))
    assert "model_rows" not in rpath.read_text() and "root_id" not in rpath.read_text()
