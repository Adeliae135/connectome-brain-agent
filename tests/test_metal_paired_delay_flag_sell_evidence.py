"""Exact byte-pinned actual MPS paired delay evidence from PR #486."""
import hashlib
import json
from pathlib import Path
from evaluation.metal_paired_delay_flag_sell_benchmark import validate_report

ROOT=Path(__file__).resolve().parents[1]/"evaluation"/"results"
HASHES={
    4096:"b2766d6590736711c036d19e4dc38793a018e6747952a60bbbb6136ae06d2115",
    65536:"6f9d4ffb28a70891f8e173bce93aa232cb9b7a4e4bc6ec18dfd1c13e4cd35f8f",
}


def test_actual_group_end_reference_and_logical_visits():
    for n,sha in HASHES.items():
        raw=(ROOT/f"metal_paired_delay_flag_sell_{n}_qc.json").read_bytes()
        assert hashlib.sha256(raw).hexdigest()==sha
        d=json.loads(raw)
        assert d["environment"]["github_sha"]=="57e8868791688f32705689d175a60963647cb04d"
        assert d["environment"]["github_run_id"]=="51932868050"
        validate_report(d,n)
        assert len(d["rows"])==2 and not d["skipped"]
        for r in d["rows"]:
            assert r["native_exact"]["spike_mismatches"]==0
            assert r["group_end_table_bytes"]=={"base":8*n,"paired":8*n}
            visits=r["logical_key_visits"]
            assert visits["logical_base_step_key_visits"]==n*16*512
            assert visits["logical_empty_step_key_visits_avoided"]==n*5408
            assert visits["logical_invalid_step_key_visits_avoided"]==n*80
            assert visits["logical_group_candidate_step_key_visits"]==n*2704
            assert r["selection"]["qualified"]==False
