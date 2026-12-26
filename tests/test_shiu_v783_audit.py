"""Bounded schema, index, polarity-provenance and subset proof."""
import json,hashlib,unittest,tempfile
from pathlib import Path
import numpy as np
import pytest
pa = pytest.importorskip("pyarrow", reason="optional source-acquisition dependency; dedicated FlyWire CI requires it")
import pyarrow.parquet as pq
from data.empirical.flywire.shiu_v783_audit import COLUMNS,read_ids,audit_graph,induced_subset,summarize

def write_fixture(p,rows):
    # explicit synthetic fixture: no assertion of biological data
    arrays={k:pa.array([row[i] for row in rows],type=pa.int64()) for i,k in enumerate(COLUMNS)}
    arrays["__index_level_0__"]=pa.array(list(range(len(rows))),type=pa.int64())
    pq.write_table(pa.table(arrays),p,row_group_size=2)

class FlyWireAuditTests(unittest.TestCase):
    def test_mapping_and_induced_edges(self):
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp);ids=p/"ids.csv";ids.write_text(",Completed\n101,True\n202,True\n303,True\n404,True\n")
            n=read_ids(ids,4)
            rows=[(101,202,0,1,3,1,3),(101,303,0,2,4,1,4),(202,101,1,0,2,-1,-2),(303,404,2,3,1,1,1)]
            f=p/"graph.parquet";write_fixture(f,rows)
            d,deg=audit_graph(f,n,4)
            assert d["unique_directed_pairs"]==4 and d["synapse_multiplicity"]==10
            assert d["source_positive"]==2 and d["source_negative"]==1
            s=induced_subset(f,n,deg,neighbors=2)
            assert s["node_count"]==3 and s["source_root_ids"]==["101","202","303"]
            assert s["model_rows"]==[[0,1,3,1,3],[0,2,4,1,4],[1,0,2,-1,-2]]
    def test_refuse_unknown_invalid_duplicate(self):
        with tempfile.TemporaryDirectory() as tmp:
            f=Path(tmp)/"graph.parquet";ids=np.asarray([101,202],dtype=np.int64)
            bad_rows=[[(101,999,0,1,3,1,3)],[(101,202,0,1,3,0,0)],
                      [(101,202,0,1,3,1,4)],[(101,202,0,1,3,1,3)]*2]
            for rows in bad_rows:
                write_fixture(f,rows)
                with self.assertRaises(ValueError):audit_graph(f,ids,len(rows))
    def test_pinned_actual_aggregate(self):
        path=Path(__file__).resolve().parents[1]/"data/empirical/flywire/shiu_v783_summary.json"
        raw=path.read_bytes()
        assert hashlib.sha256(raw).hexdigest()=="9912c65653e71b5d38a031c618c35cce7c6fb3deacd571ec0590785beade5725"
        d=json.loads(raw)
        assert d["kind"]=="flywire_shiu_v783_structural_summary_v1"
        g=d["graph"];assert g["neurons"]==138639 and g["unique_directed_pairs"]==15091983 and g["synapse_multiplicity"]==54492922
        assert g["duplicate_rows"]==g["root_index_mismatches"]==g["source_mixed_sign"]==0
        s=d["induced_subset"];assert s["node_count"]==33 and s["directed_pairs"]==190 and s["synapse_multiplicity"]==2963
        assert "source_root_ids" not in s and "model_rows" not in s

    def test_registry_separates_original_and_author_model(self):
        from data.brain_data_registry import load_registry,validate_registry
        registry=load_registry()
        assert validate_registry(registry)==[]
        rows={r["dataset_id"]:r for r in registry["datasets"]}
        assert rows["flywire-fafb-v783"]["integration_status"]=="metadata_registered"
        row=rows["flywire-shiu-v783-author-model"]
        assert row["species"]==["Drosophila melanogaster"]
        assert row["integration_status"]=="acquired_verified_not_integrated"
