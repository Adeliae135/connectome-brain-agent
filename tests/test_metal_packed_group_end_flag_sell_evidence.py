"""Exact byte-pinned actual MPS packed group-end rank evidence from PR #485."""
import hashlib
import json
from pathlib import Path
from evaluation.metal_packed_group_end_flag_sell_benchmark import validate_report

ROOT=Path(__file__).resolve().parents[1]/"evaluation"/"results"
HASHES={
    4096:"55ac601d379045b5d30da1be06af9389a159316b58ea196894e606b64e5f5dce",
    65536:"a0db0b5b438520123e1a7611c9a6a0ffcc4d5e76bd92d7c770955aa0bdc86bda",
}


def test_actual_group_end_reference_and_logical_visits():
    for n,sha in HASHES.items():
        raw=(ROOT/f"metal_packed_group_end_flag_sell_{n}_qc.json").read_bytes()
        assert hashlib.sha256(raw).hexdigest()==sha
        d=json.loads(raw)
        assert d["environment"]["github_sha"]=="5370775d77faf86fe2cc9816158039055e6ecd1a"
        assert d["environment"]["github_run_id"]=="51931506001"
        validate_report(d,n)
        assert len(d["rows"])==2 and not d["skipped"]
        for r in d["rows"]:
            assert r["native_exact"]["spike_mismatches"]==0
            assert r["group_end_table_bytes"]=={"base":32*n,"packed":8*n}
            visits=r["logical_key_visits"]
            assert visits["logical_base_step_key_visits"]==n*16*512
            assert visits["logical_empty_step_key_visits_avoided"]==n*5408
            assert visits["logical_invalid_step_key_visits_avoided"]==n*80
            assert visits["logical_group_candidate_step_key_visits"]==n*2704
            assert r["selection"]["qualified"]==(n==65536 or r["regime"]=="stress")
