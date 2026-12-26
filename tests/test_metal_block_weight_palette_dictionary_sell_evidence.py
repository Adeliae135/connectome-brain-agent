"""Exact byte-pinned actual MPS block weight palette evidence from PR #493."""
import hashlib
import json
from pathlib import Path
from evaluation.metal_block_weight_palette_dictionary_sell_benchmark import validate_report

ROOT=Path(__file__).resolve().parents[1]/"evaluation"/"results"
HASHES={
    4096:"f81be6281bddece4fa4ec02d287f7283547205f64d1a48510d2e1c6d16113762",
    65536:"a92f51e53b85a87f4540587afc9699e55a7a3277df78ab7c822efeac72553c15",
}


def test_actual_group_end_reference_and_logical_visits():
    for n,sha in HASHES.items():
        raw=(ROOT/f"metal_block_weight_palette_dictionary_sell_{n}_qc.json").read_bytes()
        assert hashlib.sha256(raw).hexdigest()==sha
        d=json.loads(raw)
        assert d["environment"]["github_sha"]=="18b812ad9713651fb8703da752eebd84c7c23444"
        assert d["environment"]["github_run_id"]=="51941261781"
        validate_report(d,n)
        assert len(d["rows"])==2 and not d["skipped"]
        for r in d["rows"]:
            assert r["native_exact"]["spike_mismatches"]==0
            assert r["group_end_table_bytes"]=={"base":8*n,"palette":8*n}
            assert r["intrinsic_table"]=={"base":4*(1+n+50),"palette":4*(1+n+50),"unique_rows":5}
            assert r["weight_buffer"]["base"]=={4096:407296,65536:6509056}[n]
            assert r["weight_buffer"]["palette"]=={4096:33268,65536:532300}[n]
            assert r["weight_buffer"]["global_unique_weights"]=={4096:8189,65536:131027}[n]
            assert r["weight_buffer"]["pointer_bytes_added"]=={4096:516,65536:8196}[n]
            visits=r["logical_key_visits"]
            assert visits["logical_base_step_key_visits"]==n*16*512
            assert visits["logical_empty_step_key_visits_avoided"]==n*({4096:5408,65536:5264 if r["regime"]=="sparse" else 4624}[n])
            assert visits["logical_invalid_step_key_visits_avoided"]==n*80
            assert visits["logical_group_candidate_step_key_visits"]==n*({4096:2704,65536:2848 if r["regime"]=="sparse" else 3488}[n])
            assert r["selection"]["qualified"]==(n==65536 or r["regime"]=="sparse")
