import copy
import hashlib
import json
import numpy as np
import pytest

from data.empirical.human_patchseq.acquire import COHORT, MAX_ASSET_BYTES
from data.empirical.human_patchseq.calibrate_passive import Observation, current_key, passive_prediction
from data.empirical.human_patchseq.independent_transfer import (
    INDEPENDENT, SOURCE_REPORT, validate_manifest, validate_selection, evaluate_cell,
)


def manifests():
    return json.loads(COHORT.read_text()), json.loads(INDEPENDENT.read_text()), SOURCE_REPORT.read_bytes()


def synthetic(level, params, number):
    v0=params[2]+20/params[1]
    o=Observation(number,current_key(level),level,20.,1000.,1000.,v0,v0,np.empty(1100))
    o.native_response_mV=passive_prediction(params,o,np.arange(1100))
    return o


def test_frozen_report_and_candidates_validated():
    p,i,r=manifests()
    params=validate_manifest(p,i,r)
    assert tuple(params)==("engineering_default","frozen_source_1","frozen_source_2","frozen_mean")
    assert params["frozen_mean"]==pytest.approx(np.mean([params["frozen_source_1"],params["frozen_source_2"]],axis=0))


@pytest.mark.parametrize("mutation",["bad_report","changed_mean","changed_source","overlap","too_big"])
def test_reject_frozen_protocol_corruption(mutation):
    p,i,r=manifests()
    if mutation=="bad_report":
        r=r+b" "
    elif mutation=="changed_mean":
        i["predeclared_transfer_candidate"]["capacitance_pF"]+=1
    elif mutation=="changed_source":
        i["frozen_source_estimates"][0]["leak_conductance_nS"]+=1
    elif mutation=="overlap":
        i["assets"][0]["asset_id"]=p["assets"][0]["asset_id"]
    else:
        i["assets"][0]["bytes"]=MAX_ASSET_BYTES+1
    with pytest.raises(ValueError):
        validate_manifest(p,i,r)


def test_exclusion_is_whole_source_group_not_only_asset():
    p,i,r=manifests()
    rows=[{"asset_id":a["asset_id"],"size":a["bytes"],"path":f"sub-old{n}/a.nwb"}
          for n,a in enumerate(p["assets"])]
    # A tiny second file from each already explored donor must stay excluded.
    rows.extend({"asset_id":f"other-old{n}","size":10,"path":f"sub-old{n}/tiny.nwb"} for n in range(4))
    groups=sorted([f"sub-new{n}" for n in range(3)],
                  key=lambda g:hashlib.sha256(f"{i['selection_seed']}:{g}".encode()).hexdigest())
    rows.extend({"asset_id":a["asset_id"],"size":a["bytes"],"path":f"{g}/b.nwb"}
                for a,g in zip(i["assets"],groups))
    validate_selection(rows,p,i)
    rows.append({"asset_id":"unplanned","size":1,"path":f"{groups[0]}/small.nwb"})
    with pytest.raises(ValueError):
        validate_selection(rows,p,i)


def test_candidate_scored_on_all_levels_without_refitting():
    p,i,r=manifests()
    frozen=validate_manifest(p,i,r)
    before=copy.deepcopy(frozen)
    rows=[(synthetic(level,frozen["frozen_mean"],j),"accepted") for j,level in enumerate([-100.,-80.,-60.,-60.])]
    report=evaluate_cell({"asset_id":"synthetic"},rows,[],frozen)
    assert report["status"]=="independent_criteria_pass"
    assert report["eligible_negative_levels"]==3
    assert report["scores"]["frozen_mean"]["level_balanced_mean_rmse_mV"]<1e-8
    assert len(report["mean_candidate_level_checks"])==3
    assert frozen==before


def test_perfect_scores_do_not_override_insufficient_levels():
    p,i,r=manifests()
    frozen=validate_manifest(p,i,r)
    rows=[(synthetic(-80.,frozen["frozen_mean"],j),"accepted") for j in range(20)]
    rows.append((synthetic(-100.,frozen["frozen_mean"],21),"unstable_voltage_baseline"))
    r=evaluate_cell({"asset_id":"synthetic"},rows,[],frozen)
    assert r["status"]=="insufficient_eligible_negative_levels"
    assert r["eligible_negative_levels"]==1
    assert r["quality_rejections"]=={"unstable_voltage_baseline":1}


def test_frozen_candidate_can_fail_without_reselection():
    p,i,r=manifests()
    frozen=validate_manifest(p,i,r)
    rows=[(synthetic(level,frozen["engineering_default"],j),"accepted") for j,level in enumerate([-100.,-80.,-40.])]
    r=evaluate_cell({"asset_id":"synthetic"},rows,[],frozen)
    assert r["status"]=="independent_criteria_fail"
    assert all(x["relative_improvement"] is None for x in r["mean_candidate_level_checks"])
