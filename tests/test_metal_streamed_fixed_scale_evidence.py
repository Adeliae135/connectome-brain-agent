"""Exact raw actual MPS streamed fixed evidence from #498, including refusal."""
import hashlib
import json
from pathlib import Path
from evaluation.metal_streamed_fixed_scale_benchmark import validate_report

ROOT=Path(__file__).resolve().parents[1]/"evaluation"/"results"
HASHES={
    131072:"bd93172d29486c8199878583f04d4e61c2572f7b945e0bfcc5a5bf976fb3f628",
    262144:"c7e8032d434c136f843a76885b83ffb873760192fadfe740ec4f972c65e79776",
}


def test_actual_streamed_scale_evidence():
    for n,digest in HASHES.items():
        raw=(ROOT/f"metal_streamed_fixed_scale_{n}_qc.json").read_bytes()
        assert hashlib.sha256(raw).hexdigest()==digest
        d=json.loads(raw)
        assert d["environment"]["github_sha"]=="bb92e63dc00e249aff5bb9e2560442e3716e79f1"
        assert d["environment"]["github_run_id"]=="51948413579"
        validate_report(d,n)
        assert d["construction"]["allowed"]
        if n==131072:
            assert d["certified_padded_slots"]==3257856
            assert len(d["rows"])==2 and not d["skipped"]
            for r in d["rows"]:
                assert r["input_exact_positions"]==67108864
                assert not r["selection"]["qualified"]
                assert r["native_exact"]["spike_mismatches"]==0
        else:
            assert d["certified_padded_slots"]==6501920
            assert not d["rows"] and len(d["skipped"])==2
            for r in d["skipped"]:
                assert r["reason"]=="insufficient_measured_headroom"
                assert r["memory"]["required_with_flags"]==2325373568
            for th in d["threshold"].values():
                assert th["reference_spikes"]==th["native_spikes"]==116508
                assert th["spike_mismatches"]==th["outside_voltage_tolerance"]==0
