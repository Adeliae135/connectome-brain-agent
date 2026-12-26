import hashlib,json,struct
from pathlib import Path
import numpy as np
import pytest
from data.microconnectome.h01_annotation_identity import decode_index,decode_annotation,INDEX_END

def test_minishard_delta_and_relationship_decoder():
    idx=np.asarray([[10,5],[100,2],[8,12]],dtype="<u8").tobytes()
    assert decode_index(idx,10)==(INDEX_END+100,8)
    assert decode_index(idx,15)==(INDEX_END+110,12)
    with pytest.raises(KeyError):decode_index(idx,99)
    raw=struct.pack("<6fI",1,2,3,4,5,6,2)+struct.pack("<IQIQ",1,48,1,49)
    c,t,rels=decode_annotation(raw)
    assert c==(1.,2.,3.,4.,5.,6.) and t==2 and rels==[(48,),(49,)]
    with pytest.raises(ValueError):decode_annotation(raw[:-1])

def test_pinned_range_identity_report():
    p=Path(__file__).resolve().parents[1]/"data/empirical/h01/h01_annotation_identity_summary.json"
    b=p.read_bytes();assert hashlib.sha256(b).hexdigest()=="b267cba17ce16adc60d2df6768d40c5872af94942d0d6466b9adca68fd85744d"
    d=json.loads(b)
    assert d["chosen"]==d["all_four_checks_exact"]==8
    assert d["chosen_discordant"]==5 and d["chosen_concordant"]==3
    assert d["linked_code_pair_counts"]=={"1→1":1,"1→2":5,"2→2":2}
    assert d["bytes_transferred"]==10862 and not d["raw_mapping_qualified"]
    assert all(all(x[k] for k in ("exact_geometry","exact_display_code","exact_pre_id","exact_post_id")) for x in d["results"])
    assert all("annotation_id" not in x and "geometry" not in x for x in d["results"])
