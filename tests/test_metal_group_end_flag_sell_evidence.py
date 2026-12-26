"""Exact byte-pinned actual MPS group-end rank evidence from PR #484."""
import hashlib
import json
from pathlib import Path
from evaluation.metal_group_end_flag_sell_benchmark import validate_report

ROOT=Path(__file__).resolve().parents[1]/"evaluation"/"results"
HASHES={
    4096:"4099155d78e3a6a5e288df54a8193bca5fe17604bd55e890a87faa8ec8620852",
    65536:"59917ad491ce013df74e267a64ee37d6345ed912ce03968ae0d65e6e9eb53922",
}


def test_actual_group_end_reference_and_logical_visits():
    for n,sha in HASHES.items():
        raw=(ROOT/f"metal_group_end_flag_sell_{n}_qc.json").read_bytes()
        assert hashlib.sha256(raw).hexdigest()==sha
        d=json.loads(raw)
        assert d["environment"]["github_sha"]=="485784fff2cc12733bd5878c27582604165d2dc7"
        assert d["environment"]["github_run_id"]=="51930154467"
        validate_report(d,n)
        assert len(d["rows"])==2 and not d["skipped"]
        for r in d["rows"]:
            assert r["native_exact"]["spike_mismatches"]==0
            assert r["group_end_table_bytes"]==32*n
            visits=r["logical_key_visits"]
            assert visits["logical_base_step_key_visits"]==n*16*512
            assert visits["logical_empty_step_key_visits_avoided"]==n*5408
            assert visits["logical_invalid_step_key_visits_avoided"]==n*80
            assert visits["logical_group_candidate_step_key_visits"]==n*2704
            assert r["selection"]["qualified"]==(n==4096 and r["regime"]=="stress")
