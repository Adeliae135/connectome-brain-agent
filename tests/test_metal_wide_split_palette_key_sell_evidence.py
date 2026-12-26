"""Exact archived actual MPS wide split scale evidence from #497."""
import hashlib
import json
from pathlib import Path
from evaluation.metal_wide_split_palette_key_sell_benchmark import validate_report

ROOT=Path(__file__).resolve().parents[1]/"evaluation"/"results"
HASHES={
    65536:"e59f71bdb8f1f1b0bf6156c824c90df226e257000e48520596c0f2fc615a14e1",
    131072:"b7ad158761a9319b0588304c6c6fd5e427a8e678f04f30520faf631ba23b1371",
}


def test_actual_wide_split_scale_evidence():
    for n,digest in HASHES.items():
        raw=(ROOT/f"metal_wide_split_palette_key_sell_{n}_qc.json").read_bytes()
        assert hashlib.sha256(raw).hexdigest()==digest
        d=json.loads(raw)
        assert d["environment"]["github_sha"]=="6645f7dd1867a1e1ccd04a74408fd602e9aa4516"
        assert d["environment"]["github_run_id"]=="51946475730"
        validate_report(d,n)
        slots={65536:1627264,131072:3257856}[n]
        assert d["certified_padded_slots"]==slots
        assert d["construction"]["allowed"] and d["construction"]["padded_slots"]==slots
        assert d["construction"]["unified_required_bytes"]=={65536:1533572608,131072:2530499584}[n]
        assert len(d["rows"])==2 and not d["skipped"]
        for r in d["rows"]:
            assert r["key_buffer"]=={"base":4*slots,"split":3*slots}
            assert r["weight_buffer"]["global_unique_weights"]=={65536:131027,131072:262054}[n]
            assert r["native_exact"]["spike_mismatches"]==0
            assert not r["selection"]["qualified"]
