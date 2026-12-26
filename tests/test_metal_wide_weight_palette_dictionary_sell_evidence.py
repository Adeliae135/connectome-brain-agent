"""Exact byte-pinned actual MPS wide weight palette evidence from PR #492."""
import hashlib
import json
from pathlib import Path
from evaluation.metal_wide_weight_palette_dictionary_sell_benchmark import validate_report

ROOT=Path(__file__).resolve().parents[1]/"evaluation"/"results"
HASHES={
    4096:"63dd0568d6271df74b68856030d915070e581e144b63efb5b9a982733e09513e",
    65536:"1878c764d9718964671a95f6fdd18f84243cba7d1336915b81d65a3dbb811d41",
}


def test_actual_group_end_reference_and_logical_visits():
    for n,sha in HASHES.items():
        raw=(ROOT/f"metal_wide_weight_palette_dictionary_sell_{n}_qc.json").read_bytes()
        assert hashlib.sha256(raw).hexdigest()==sha
        d=json.loads(raw)
        assert d["environment"]["github_sha"]=="914e6db445ce7d64aacee3894d0d179fe6c30316"
        assert d["environment"]["github_run_id"]=="51940244039"
        validate_report(d,n)
        assert len(d["rows"])==2 and not d["skipped"]
        for r in d["rows"]:
            assert r["native_exact"]["spike_mismatches"]==0
            assert r["group_end_table_bytes"]=={"base":8*n,"palette":8*n}
            assert r["intrinsic_table"]=={"base":4*(1+n+50),"palette":4*(1+n+50),"unique_rows":5}
            assert r["weight_buffer"]["base"]=={4096:407296,65536:6509056}[n]
            assert r["weight_buffer"]["palette"]==16384
            assert r["weight_buffer"]["palette_count"]==4096
            visits=r["logical_key_visits"]
            assert visits["logical_base_step_key_visits"]==n*16*512
            assert visits["logical_empty_step_key_visits_avoided"]==n*5408
            assert visits["logical_invalid_step_key_visits_avoided"]==n*80
            assert visits["logical_group_candidate_step_key_visits"]==n*2704
            assert r["selection"]["qualified"]==(n==65536)
