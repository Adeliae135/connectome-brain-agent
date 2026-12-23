import hashlib
import json

import pytest

from data.empirical.human_morphology import verify_swc as v


GOOD = b"""# SCALE 1.0 1.0 1.0
1 1 0 0 0 2 -1
2 1 0 0 1 2 1
3 3 0 0 2 0.5 2
4 3 0 3 2 0.4 3
5 3 4 0 2 0.4 3
6 2 0 0 -5 0.7 1
"""


def test_bounded_topology_and_length():
    r=v.inspect_swc(GOOD)
    assert r["nodes"]==6 and r["edges"]==5
    assert r["neurite_terminal_nodes"]==3 and r["neurite_branch_nodes"]==1
    assert r["length_by_child_type_um"]=={"axon":5.0,"basal_dendrite":8.0}
    assert r["neurite_length_um"]==13.0
    assert r["nodes_by_type"]=={"soma":2,"axon":1,"basal_dendrite":3}


@pytest.mark.parametrize("bad",[
    GOOD.replace(b"1 1 0 0 0 2 -1",b"1 1 0 0 0 2 6"),
    GOOD.replace(b"6 2 0 0 -5 0.7 1",b"6 2 0 0 -5 0.7 -1"),
    GOOD.replace(b"0 3 2 0.4 3",b"0 3 2 0.4 99"),
    GOOD.replace(b"0 3 2 0.4 3",b"0 3 2 0.4 4"),
    GOOD.replace(b"4 3 0 3",b"3 3 0 3"),
    GOOD.replace(b"4 3 0 3 2 0.4 3",b"4 7 0 3 2 0.4 3"),
    GOOD.replace(b"0 3 2 0.4 3",b"0 NaN 2 0.4 3"),
    GOOD.replace(b"0 3 2 0.4 3",b"0 3 2 0 3"),
    GOOD.replace(b"SCALE 1.0 1.0 1.0",b"SCALE 2.0 1.0 1.0"),
    GOOD.replace(b"4 3 0 3 2 0.4 3",b"4 1 0 3 2 0.4 3"),
])
def test_invalid_trees_are_rejected(bad):
    with pytest.raises(ValueError):
        v.inspect_swc(bad)


def test_zero_length_is_visible_not_invented():
    r=v.inspect_swc(GOOD.replace(b"0 3 2 0.4 3",b"0 0 2 0.4 3"))
    assert r["zero_length_edges"]==1
    assert r["neurite_length_um"]==10.0


def test_license_scope_and_cohort_fail_before_fetch(monkeypatch):
    monkeypatch.setattr(v,"fetch",lambda *_: pytest.fail("unexpected network"))
    with pytest.raises(ValueError,match="noncommercial"):
        v.run()
    c=json.loads(v.COHORT.read_text())
    c["assets"][0]["bytes"]=2_000_001
    with pytest.raises(ValueError,match="invalid byte/hash"):
        v.validate_cohort(c)


def test_same_byte_count_is_not_integrity():
    pin={"bytes":len(GOOD),"sha256":hashlib.sha256(GOOD).hexdigest()}
    with pytest.raises(ValueError,match="pinned SWC"):
        v.verify_bytes(GOOD.replace(b"0.4",b"0.3"),pin)


def test_metadata_path_and_identity():
    a=json.loads(v.COHORT.read_text())["assets"][0]
    m={**a,"scientific_name":None,"brain_region":["neocortex"],
       "physical_Integrity":a["physical_integrity"],"neuron_name":"sample"}
    assert v.source_path(m,a)=="/dableFiles/allen%20cell%20types/CNG%20version/sample.CNG.swc"
    with pytest.raises(ValueError,match="provenance"):
        v.source_path({**m,"species":"mouse"},a)
    with pytest.raises(ValueError,match="name"):
        v.source_path({**m,"neuron_name":"../../escape"},a)
