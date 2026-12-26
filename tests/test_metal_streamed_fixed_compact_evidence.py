"""Pinned complete actual 262K independent regime reports."""
import hashlib,json
from pathlib import Path
import pytest
from evaluation.metal_streamed_fixed_compact_benchmark import validate_compact_report

HASHES={
"sparse":"761e2cc69881f6de884ef9b76a4205935751524e715821034011c82b0e348e3d",
"stress":"53bbb12ec24a6391dc4b11f093f665ff8142d947c389b0187a912ad6805b9c64",
}
@pytest.mark.parametrize("regime",list(HASHES))
def test_pinned_compact_regime(regime):
    raw=(Path(__file__).resolve().parents[1]/f"evaluation/results/metal_streamed_fixed_compact_262144_{regime}_qc.json").read_bytes()
    assert hashlib.sha256(raw).hexdigest()==HASHES[regime]
    d=json.loads(raw)
    validate_compact_report(d,regime)
    assert d["environment"]["github_run_id"]=="51955189198"
    assert d["environment"]["github_sha"]=="6069219e187c56e06c0d18e380905d53303bbbc1"
    assert len(d["rows"])==1 and not d["skipped"]
    assert d["rows"][0]["regime"]==regime
    assert not d["rows"][0]["selection"]["qualified"]
    assert d["threshold"]["base"]["native_spikes"]==116508
