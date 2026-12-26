"""Exact byte-pinned actual MPS split-key evidence from PR #494."""
import hashlib
import json
from pathlib import Path

from evaluation.metal_split_palette_key_sell_benchmark import validate_report

ROOT=Path(__file__).resolve().parents[1]/"evaluation"/"results"
HASHES={
    4096:"347f5910711593289b58a820f230d47654a8ebebd96fb4ee1723d1fb4215985f",
    65536:"aaa9b4f9233010e10eb52ebcce37c06aedd93597b92a0fc5a0fa36cf3af91ff1",
}


def test_actual_split_key_evidence():
    for n,digest in HASHES.items():
        raw=(ROOT/f"metal_split_palette_key_sell_{n}_qc.json").read_bytes()
        assert hashlib.sha256(raw).hexdigest()==digest
        d=json.loads(raw)
        assert d["environment"]["github_sha"]=="3d3f8493ba29e999a29dd8d4d53e8211e087d967"
        assert d["environment"]["github_run_id"]=="51942474275"
        validate_report(d,n)
        assert len(d["rows"])==2 and not d["skipped"]
        for r in d["rows"]:
            assert r["native_exact"]["spike_mismatches"]==0
            assert r["key_buffer"]=={
                "base":{4096:407296,65536:6509056}[n],
                "split":{4096:305472,65536:4881792}[n],
            }
            assert r["weight_buffer"]["base"]==r["weight_buffer"]["split"]=={4096:33268,65536:532300}[n]
            assert r["weight_buffer"]["global_unique_weights"]=={4096:8189,65536:131027}[n]
            assert r["selection"]["qualified"]==(r["regime"]=="sparse")
            if n==65536 and r["regime"]=="sparse":
                assert r["paired"]["split"]["faster_pairs"]==5
