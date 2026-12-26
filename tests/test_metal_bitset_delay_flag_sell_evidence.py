"""Exact byte-pinned actual MPS bitset delay evidence from PR #487."""
import hashlib
import json
from pathlib import Path
from evaluation.metal_bitset_delay_flag_sell_benchmark import validate_report

ROOT=Path(__file__).resolve().parents[1]/"evaluation"/"results"
HASHES={
    4096:"5fb4add4cc078d4184cd88f345dd2eed02a55267e7df6b87da91109746ca1b07",
    65536:"ba2669ddf8075657f575b7773abcf7de73fc285ffdd0a4e12f568d50734e7f03",
}


def test_actual_group_end_reference_and_logical_visits():
    for n,sha in HASHES.items():
        raw=(ROOT/f"metal_bitset_delay_flag_sell_{n}_qc.json").read_bytes()
        assert hashlib.sha256(raw).hexdigest()==sha
        d=json.loads(raw)
        assert d["environment"]["github_sha"]=="3a8787c1e307c5223885376c3717e517c421f1cd"
        assert d["environment"]["github_run_id"]=="51934031747"
        validate_report(d,n)
        assert len(d["rows"])==2 and not d["skipped"]
        for r in d["rows"]:
            assert r["native_exact"]["spike_mismatches"]==0
            assert r["group_end_table_bytes"]=={"base":8*n,"bitset":8*n}
            assert r["flag_storage_bytes"]=={"base":1024,"bitset":32}
            visits=r["logical_key_visits"]
            assert visits["logical_base_step_key_visits"]==n*16*512
            assert visits["logical_empty_step_key_visits_avoided"]==n*5408
            assert visits["logical_invalid_step_key_visits_avoided"]==n*80
            assert visits["logical_group_candidate_step_key_visits"]==n*2704
            assert r["selection"]["qualified"]==False
