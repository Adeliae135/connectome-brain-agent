"""Exact byte-pinned actual MPS uniform weight dictionary evidence from PR #490."""
import hashlib
import json
from pathlib import Path
from evaluation.metal_uniform_weight_dictionary_sell_benchmark import validate_report

ROOT=Path(__file__).resolve().parents[1]/"evaluation"/"results"
HASHES={
    4096:"04bc7c116bf3086ecea1200e78b1793bea86ab1180c91b540ce931191981241f",
    65536:"6f839c7a23f4128583dd0f7320b824fb87fdf4374bb9599ef03fdfb092893777",
}


def test_actual_group_end_reference_and_logical_visits():
    for n,sha in HASHES.items():
        raw=(ROOT/f"metal_uniform_weight_dictionary_sell_{n}_qc.json").read_bytes()
        assert hashlib.sha256(raw).hexdigest()==sha
        d=json.loads(raw)
        assert d["environment"]["github_sha"]=="d5d2b7aa20a8fd6f20a887dd323c7434a4e55e5e"
        assert d["environment"]["github_run_id"]=="51937586321"
        validate_report(d,n)
        assert len(d["rows"])==2 and not d["skipped"]
        for r in d["rows"]:
            assert r["native_exact"]["spike_mismatches"]==0
            assert r["group_end_table_bytes"]=={"base":8*n,"uniform":8*n}
            assert r["intrinsic_table"]=={"base":4*(1+n+50),"uniform":4*(1+n+50),"unique_rows":5}
            assert r["weight_buffer"]["base"]=={4096:407296,65536:6509056}[n]
            assert r["weight_buffer"]["uniform"]==4
            visits=r["logical_key_visits"]
            assert visits["logical_base_step_key_visits"]==n*16*512
            assert visits["logical_empty_step_key_visits_avoided"]==n*5408
            assert visits["logical_invalid_step_key_visits_avoided"]==n*80
            assert visits["logical_group_candidate_step_key_visits"]==n*2704
            assert r["selection"]["qualified"]==(n==65536 and r["regime"]=="stress")
