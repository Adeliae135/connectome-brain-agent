"""Exact byte-pinned actual MPS scale evidence from PR #482."""
import hashlib
import json
from pathlib import Path

from evaluation.metal_fixed_activity_scale import validate_report

ROOT = Path(__file__).resolve().parents[1] / "evaluation" / "results"
HASHES = {
    4096:"17a4e166d9f91959d6aba228f6ce2a1992f6d1f39d0c71d117b7b6fcfcd77b48",
    65536:"3f5b5c9f7292ee8945b52d890941eb19a1be4e776f1adb01a5c55b21746af0b1",
    131072:"0be1e246b72fa13a6166faf6dec71dfad52fdb013564489eaa78762d97f8a0c6",
    262144:"defac6b98178b0c500725f3a060c40d72bdd1d0a0c6fd94951475a114e8e3035",
}


def test_scale_reports_are_actual_and_complete_or_refused():
    for n,sha in HASHES.items():
        raw=(ROOT/f"metal_fixed_activity_scale_{n}_qc.json").read_bytes()
        assert hashlib.sha256(raw).hexdigest()==sha
        d=json.loads(raw)
        assert d["environment"]["github_sha"]=="8fa78a1a39de88420c66c6d542d3cd2f9af87604"
        assert d["environment"]["github_run_id"]=="51927083019"
        validate_report(d,n)
        if n==262144:
            assert not d["rows"] and len(d["skipped"])==2
            assert not d["construction"]["allowed"]
            assert d["construction"]["host_available_bytes"]==3404414976
            assert d["construction"]["unified_required_bytes"]==3590324224
        else:
            assert len(d["rows"])==2 and not d["skipped"]
            assert all(row["native_exact_boundaries"]=="passed" for row in d["rows"])
            assert all(row["native_exact"]["spike_mismatches"]==0 for row in d["rows"])
