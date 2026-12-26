"""Exact byte-pinned actual MPS heterogeneous weight palette evidence from PR #491."""
import hashlib
import json
from pathlib import Path
from evaluation.metal_weight_palette_dictionary_sell_benchmark import validate_report

ROOT=Path(__file__).resolve().parents[1]/"evaluation"/"results"
HASHES={
    4096:"30fcdaf6d8737a9a463075c1405d0a1cd3ab85363a2d22c965f504fe4986e794",
    65536:"e079118d6ba1b7ead69755b001658cb43018095a1cf9f80f1ffc74d582416d1d",
}


def test_actual_group_end_reference_and_logical_visits():
    for n,sha in HASHES.items():
        raw=(ROOT/f"metal_weight_palette_dictionary_sell_{n}_qc.json").read_bytes()
        assert hashlib.sha256(raw).hexdigest()==sha
        d=json.loads(raw)
        assert d["environment"]["github_sha"]=="5aa038fbc13848dbf5aa8a5db101898667056ca5"
        assert d["environment"]["github_run_id"]=="51938865985"
        validate_report(d,n)
        assert len(d["rows"])==2 and not d["skipped"]
        for r in d["rows"]:
            assert r["native_exact"]["spike_mismatches"]==0
            assert r["group_end_table_bytes"]=={"base":8*n,"palette":8*n}
            assert r["intrinsic_table"]=={"base":4*(1+n+50),"palette":4*(1+n+50),"unique_rows":5}
            assert r["weight_buffer"]["base"]=={4096:407296,65536:6509056}[n]
            assert r["weight_buffer"]["palette"]==28
            assert r["weight_buffer"]["palette_count"]==7
            visits=r["logical_key_visits"]
            assert visits["logical_base_step_key_visits"]==n*16*512
            assert visits["logical_empty_step_key_visits_avoided"]==n*(5248 if n==65536 and r["regime"]=="stress" else 5408)
            assert visits["logical_invalid_step_key_visits_avoided"]==n*80
            assert visits["logical_group_candidate_step_key_visits"]==n*(2864 if n==65536 and r["regime"]=="stress" else 2704)
            assert r["selection"]["qualified"]==(n==65536 and r["regime"]=="stress")
