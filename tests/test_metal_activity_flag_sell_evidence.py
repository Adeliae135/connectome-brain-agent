"""Byte-pinned actual native MPS emission flag evidence, PR #483."""
import hashlib
import json
from pathlib import Path
from evaluation.metal_activity_flag_sell_benchmark import validate_report

ROOT=Path(__file__).resolve().parents[1]/"evaluation"/"results"
HASHES={
    4096:"237e0003dd4b056ceff25c3e3e6297373ea160bd71f806f184be9331226e6e6a",
    65536:"de0995b62e9674497b52f100c7a4e23f378093fbc7a74063c8b491109ff5b19d",
}

def test_actual_emission_flag_evidence():
    for n,sha in HASHES.items():
        raw=(ROOT/f"metal_activity_flag_sell_{n}_qc.json").read_bytes()
        assert hashlib.sha256(raw).hexdigest()==sha
        d=json.loads(raw)
        assert d["environment"]["github_sha"]=="a9848bd3548a238d27f5712452493bdfb7a7d6bd"
        assert d["environment"]["github_run_id"]=="51928751630"
        validate_report(d,n)
        assert len(d["rows"])==2 and not d["skipped"]
        for row in d["rows"]:
            assert row["selection"]["selected"]=="base" and not row["selection"]["qualified"]
            assert row["native_exact_boundaries"]=={
                "checkpoint":"passed","flag_exact":"passed","zero_emission_steps":341,
                "valid_delay_step_pairs":2028,"empty_delay_step_pairs":1352,
            }
