"""Exact byte-pinned actual MPS intrinsic dictionary evidence from PR #488."""
import hashlib
import json
from pathlib import Path
from evaluation.metal_intrinsic_dictionary_sell_benchmark import validate_report

ROOT=Path(__file__).resolve().parents[1]/"evaluation"/"results"
HASHES={
    4096:"89dabdc463ee7972574490be2d54bdf6b561384a87eb6067c8adafa33d31e78c",
    65536:"380a620552ba276a09c87f062780416bf8343d6f1eb00122c6c263dd37bcf5b4",
}


def test_actual_group_end_reference_and_logical_visits():
    for n,sha in HASHES.items():
        raw=(ROOT/f"metal_intrinsic_dictionary_sell_{n}_qc.json").read_bytes()
        assert hashlib.sha256(raw).hexdigest()==sha
        d=json.loads(raw)
        assert d["environment"]["github_sha"]=="15081802934f0a821f90a2a19f232fc48d78fd91"
        assert d["environment"]["github_run_id"]=="51935327212"
        validate_report(d,n)
        assert len(d["rows"])==2 and not d["skipped"]
        for r in d["rows"]:
            assert r["native_exact"]["spike_mismatches"]==0
            assert r["group_end_table_bytes"]=={"base":8*n,"dictionary":8*n}
            assert r["intrinsic_table"]=={"base":40*n,"dictionary":4*(1+n+50),"unique_rows":5}
            visits=r["logical_key_visits"]
            assert visits["logical_base_step_key_visits"]==n*16*512
            assert visits["logical_empty_step_key_visits_avoided"]==n*5408
            assert visits["logical_invalid_step_key_visits_avoided"]==n*80
            assert visits["logical_group_candidate_step_key_visits"]==n*2704
            assert r["selection"]["qualified"]==(n==65536)
