import hashlib,json,struct
from pathlib import Path
import numpy as np
import pytest
from data.microconnectome.h01_annotation_type_crosscheck import DT,parse_spatial,crosscheck

def test_exact_geometry_mismatch_and_duplicate_gate():
    a=np.zeros(2,dtype=DT);a["xyz"]=[[1,2,3,4,5,6],[3,2,1,6,5,4]];a["type"]=[2,1]
    raw=struct.pack("<Q",2)+a.tobytes()+np.array([44,55],dtype="<u8").tobytes()
    b=parse_spatial(raw)
    def row(coords,t):
        return {"pre_synaptic_site":{"centroid":dict(zip("xyz",map(int,coords[:3])))},
          "post_synaptic_partner":{"centroid":dict(zip("xyz",map(int,coords[3:])))}, "type":t}
    r=crosscheck([row(a[0]["xyz"],1),row(a[1]["xyz"],1)],b)
    assert r["concordant_codes"]==1 and r["discordant_codes"]==1
    assert not r["raw_polarity_mapping_qualified"]
    dup=crosscheck([row(a[0]["xyz"],1),row(a[0]["xyz"],2)],b)
    assert dup["ambiguous_geometry_keys"]==1 and dup["exact_unique_directed_geometry_matches"]==0
    with pytest.raises(ValueError):parse_spatial(raw[:-1])

def test_pinned_actual_disagreement():
    p=Path(__file__).resolve().parents[1]/"data/empirical/h01/h01_annotation_type_summary.json"
    raw=p.read_bytes();assert hashlib.sha256(raw).hexdigest()=="24d4740e0f1a515f1fdd355644f7c75981a90142d798e5b3e8d1f8115511fcb6"
    d=json.loads(raw)["result"]
    assert d["display_annotations"]==9997
    assert d["exact_unique_directed_geometry_matches"]==53
    assert d["type_pair_counts"]=={"1→1":14,"1→2":5,"2→2":34}
    assert d["concordant_codes"]==48 and d["discordant_codes"]==5
    assert d["ambiguous_geometry_keys"]==d["reverse_geometry_matches"]==0
    assert not d["raw_polarity_mapping_qualified"]
