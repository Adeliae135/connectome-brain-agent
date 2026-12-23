from types import SimpleNamespace
import numpy as np
import pytest
from data.empirical.human_patchseq import l1_raw_calibration as l


def test_selection_bounded_distinct_and_deterministic():
    rows=[{"path":f"sub-{i}/a.nwb","size":60_000_000,"asset_id":str(i)} for i in range(8)]
    rows.extend([{"path":"sub-0/b.nwb","size":12_000_000,"asset_id":"smaller"},
                 {"path":"sub-10/x.nwb","size":80_000_001,"asset_id":"oversize"}])
    result=l.select_assets(rows)
    assert result==l.select_assets(list(reversed(rows)))
    assert len(result)<=6 and sum(r["size"] for r in result)<=240_000_000
    assert len({r["path"].split("/")[0] for r in result})==len(result)
    assert not any(r["asset_id"] in ("0","oversize") for r in result)


def test_active_locked_group_missing_cannot_reassign():
    steps=[10,20,30,40,50,60]
    rows=[{"step_pA":x,"status":"accepted" if x!=20 else "unstable_voltage_baseline"} for x in steps]
    rows.append({"step_pA":300,"status":"predeclared_current_range"})
    r=l.active_preflight(rows,"exploratory_criteria_pass")
    assert r["split_levels_pA"]["heldout"]==[20.,50.]
    assert r["missing_heldout_levels_pA"]==[20.]
    assert r["status"]=="insufficient_quality_after_locked_split"
    assert l.active_preflight(rows,"exploratory_criteria_fail")["status"]=="not_eligible_passive_criteria"


def test_active_complete_levels_only_preflight_not_fit():
    rows=[{"step_pA":x,"status":"accepted"} for x in (10,20,30,40,50)]
    r=l.active_preflight(rows,"exploratory_criteria_pass")
    assert r["status"]=="eligible_for_separate_active_fit_not_fitted"
    assert r["missing_heldout_levels_pA"]==[]


def test_active_repeats_keep_same_partition_and_at_least_one_qualified():
    rows=[{"step_pA":x,"status":"accepted"} for x in (10,20,30,40,50)]
    rows.append({"step_pA":20,"status":"ambiguous_spike_crossing"})
    r=l.active_preflight(rows,"exploratory_criteria_pass")
    assert r["status"]=="eligible_for_separate_active_fit_not_fitted"
    assert r["split_levels_pA"]["heldout"]==[20.]


def series(kind,number,electrode,data):
    obj=type(kind,(),{})()
    obj.sweep_number=number
    obj.electrode=electrode
    obj.stimulus_description="test"
    obj.rate=1000.
    obj.starting_time=0.
    obj.unit="volts" if kind=="CurrentClampSeries" else "amperes"
    obj.data=data
    obj.conversion=1.
    obj.offset=0.
    return obj


def test_source_species_case_and_invalid_pairs_accounted():
    electrode=object()
    current=np.zeros(1300);current[150:1150]=-20e-12
    voltage=np.full(1300,-.065)
    n=SimpleNamespace(subject=SimpleNamespace(species="Homo Sapiens"),
        acquisition={"a":series("CurrentClampSeries",1,electrode,voltage),
                     "bad":series("CurrentClampSeries",2,electrode,np.full(500,np.nan))},
        stimulus={"s":series("CurrentClampStimulusSeries",1,electrode,current),
                  "bad":series("CurrentClampStimulusSeries",2,electrode,np.zeros(500))})
    inv,neg,pos,act=l.inspect_nwb(n)
    assert inv["clamp_pair_inventory"]==2 and inv["current_clamp_pairs"]==1
    assert inv["rejected_pair_counts"]=={"ValueError: nonfinite sweep":1}
    assert len(neg)==1 and pos==[] and act==[]
    n.subject.species="mouse"
    with pytest.raises(ValueError,match="human"):
        l.inspect_nwb(n)
