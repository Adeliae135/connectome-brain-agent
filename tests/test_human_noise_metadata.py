import pytest
from data.empirical.allen_cell_types import human_noise_metadata as h

def cell(n,layer="1",species="Homo sapiens"):
    return {"specimen__id":n,"structure__layer":layer,"structure_parent__acronym":"MTG","donor__species":species}

def sweep(n,name,state="auto_passed",units="Amps",specimen=1):
    return {"specimen_id":specimen,"sweep_number":n,"stimulus_name":name,"stimulus_units":units,"workflow_state":state}

def test_layer_first_and_nonhuman_rejected():
    rows=[cell(1,"2"),cell(2),cell(3,""),cell(4)]
    _,selected=h.select_inventory(rows)
    assert [x["layer"] for x in selected]==["1","1","2"]
    with pytest.raises(ValueError): h.select_inventory([cell(2,species="Mus musculus")])
    with pytest.raises(ValueError): h.select_inventory([cell(1),cell(1)])

def test_two_distinct_qc_sweeps_each_seed_required():
    c={"specimen_id":1,"layer":"1","area":"MTG"}
    rows=[sweep(1,"Noise 1"),sweep(2,"Noise 1","manual_passed"),sweep(3,"Noise 2"),sweep(4,"Noise 2","failed"),sweep(5,"Noise 2",units="Volts")]
    a=h.summarize_sweeps(c,rows)
    assert a["status"]=="insufficient_repeat_metadata" and a["accepted_counts"]=={"Noise 1":2,"Noise 2":1}
    a=h.summarize_sweeps(c,rows+[sweep(6,"Noise 2")])
    assert a["status"]=="eligible_repeat_metadata"
    with pytest.raises(ValueError): h.summarize_sweeps(c,rows+[rows[0]])

def test_bounded_mock_discovery(monkeypatch):
    def query(model,criteria,fields,limit):
        if model=="ApiCellTypesSpecimenDetail":
            assert tuple(fields)==h.SPEC_FIELDS
            return [cell(1),cell(2,"2")]
        n=1 if "$eq1]" in criteria else 2
        return [sweep(i,"Noise 1" if i<3 else "Noise 2",specimen=n) for i in range(1,5)]
    monkeypatch.setattr(h,"query",query)
    r=h.discover()
    assert r["status"]=="candidate_metadata_ready"
    assert r["selected"][0]["layer"]=="1" and r["eligible_l1"]==1 and r["eligible_non_l1"]==1
    assert r["raw_bytes_downloaded"]==0 and r["model_promotion"] is False

def test_incomplete_does_not_pin(monkeypatch):
    def query(model,criteria,fields,limit):
        if model=="ApiCellTypesSpecimenDetail": return [cell(1),cell(2)]
        raise ValueError("incomplete")
    monkeypatch.setattr(h,"query",query)
    r=h.discover()
    assert r["selected"]==[] and r["screen_complete"] is False
