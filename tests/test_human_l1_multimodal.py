import copy
import json
import numpy as np
import pytest

from data.empirical.human_l1_multimodal import verify_linkage as v


def fixture():
    def cell(i, ephys, morph, failed="False"):
        return {"spec_id":str(i),"sample_id":f"s{i}","species":"human","t-type":"type",
                "tx_qc":"True","has_ephys":ephys,"has_morph":morph,"failed_qc":failed,
                "failed_fx_long_squares":"False","l1_type":"True",
                "input_resistance":"100" if ephys=="True" else "",
                "tau":"0.02" if ephys=="True" else "",
                "rheobase_i":"30" if ephys=="True" else "",
                "axon_total_length":"1000" if morph=="True" else "",
                "basal_dendrite_total_length":"500" if morph=="True" else ""}
    strict=[cell(1,"True","True"),cell(2,"True","False",""),cell(3,"False","False")]
    morph=[{"specimen_id":"1","axon_total_length":"1000","basal_dendrite_total_length":"500"}]
    genes=list(v.MARKERS)
    samples=["s1","s2","s4"]
    annotations=[{"sample_id":s,"spec_id":s[1:]} for s in samples]
    expression=np.ones((len(genes),len(samples)))
    return strict,morph,expression,genes,samples,annotations


def test_dual_identity_and_qc_missing_does_not_pass():
    r=v.validate_linkage(*fixture())
    assert r["exact_sample_and_specimen_matches"]==2
    assert r["strict_unmatched"]==1 and r["expression_not_in_strict"]==1
    assert r["matched_qc_long_square_ephys"]==1 and r["matched_qc_ephys_and_morphology"]==1
    assert r["marker_summary"]["GAD1"]["detected_fpkm_gt_zero"]==2


@pytest.mark.parametrize("mutation",["sample_conflict","specimen_conflict","duplicate","axis_order","morph_value","missing_morph","nan","negative","species","unexpected_qc"])
def test_reject_mismatched_scientific_records(mutation):
    strict,morph,expression,genes,samples,ann=fixture()
    if mutation=="sample_conflict":
        strict[0]["spec_id"]="5"
    elif mutation=="specimen_conflict":
        strict[0]["sample_id"]="s5"
    elif mutation=="duplicate":
        ann.append(copy.deepcopy(ann[0]))
    elif mutation=="axis_order":
        ann.reverse()
    elif mutation=="morph_value":
        morph[0]["axon_total_length"]="900"
    elif mutation=="missing_morph":
        morph.clear()
    elif mutation=="nan":
        expression[0,0]=np.nan
    elif mutation=="negative":
        expression[0,0]=-1
    elif mutation=="species":
        strict[0]["species"]="mouse"
    else:
        strict[0]["failed_qc"]="unknown"
    with pytest.raises(ValueError):
        v.validate_linkage(strict,morph,expression,genes,samples,ann)


def test_csv_filters_unneeded_fields():
    assert v.select_csv(b"sample_id,irrelevant\ns1,unused\n",("sample_id",))==[{"sample_id":"s1"}]


def test_scope_and_pin_before_fetch(monkeypatch):
    monkeypatch.setattr(v,"fetch",lambda *_: pytest.fail("network not authorized"))
    with pytest.raises(ValueError,match="noncommercial"):
        v.run()
    p=json.loads(v.PINS.read_text())
    p["files"][v.EXPR]["bytes"]=15_000_001
    with pytest.raises(ValueError,match="file pin"):
        v.verify_pins(p)
