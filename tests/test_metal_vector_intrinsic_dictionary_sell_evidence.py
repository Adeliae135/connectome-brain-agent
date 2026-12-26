"""Exact byte-pinned actual MPS vector intrinsic dictionary evidence from PR #489."""
import hashlib
import json
from pathlib import Path
from evaluation.metal_vector_intrinsic_dictionary_sell_benchmark import validate_report

ROOT=Path(__file__).resolve().parents[1]/"evaluation"/"results"
HASHES={
    4096:"63dc3a754fb2f238753c3f737a69a8a0b0e0796af3b1351339ade038b99828d8",
    65536:"b66f4e767752695667731b287220c4984ab5d6b6da798771da15af295c856099",
}


def test_actual_group_end_reference_and_logical_visits():
    for n,sha in HASHES.items():
        raw=(ROOT/f"metal_vector_intrinsic_dictionary_sell_{n}_qc.json").read_bytes()
        assert hashlib.sha256(raw).hexdigest()==sha
        d=json.loads(raw)
        assert d["environment"]["github_sha"]=="b2680c33f8d20e0506bd1a59cf87edb7ca955d17"
        assert d["environment"]["github_run_id"]=="51936456076"
        validate_report(d,n)
        assert len(d["rows"])==2 and not d["skipped"]
        for r in d["rows"]:
            assert r["native_exact"]["spike_mismatches"]==0
            assert r["group_end_table_bytes"]=={"base":8*n,"vector":8*n}
            assert r["intrinsic_table"]=={"base":4*(1+n+50),"vector":4*(n+64),"unique_rows":5}
            visits=r["logical_key_visits"]
            assert visits["logical_base_step_key_visits"]==n*16*512
            assert visits["logical_empty_step_key_visits_avoided"]==n*5408
            assert visits["logical_invalid_step_key_visits_avoided"]==n*80
            assert visits["logical_group_candidate_step_key_visits"]==n*2704
            assert r["selection"]["qualified"]==(n==4096 and r["regime"]=="sparse")
