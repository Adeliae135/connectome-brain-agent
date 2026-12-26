"""Preserve actual negative temporal optimization evidence."""
import hashlib,json
from pathlib import Path
from evaluation.metal_temporal_two_step_benchmark import validate_report
def test_exact_negative_temporal_report():
    raw=(Path(__file__).resolve().parents[1]/"evaluation/results/metal_temporal_two_step_4096_qc.json").read_bytes()
    assert hashlib.sha256(raw).hexdigest()=="889042a29d44e557425a1bf71b4420b288e2b9a5412a42a72c984e1e06ce19b2"
    d=json.loads(raw);validate_report(d,4096)
    assert d["environment"]["github_run_id"]=="51960285421"
    assert d["environment"]["github_sha"]=="6fc1e833bcc9ad760aa73f258bbb869dde3017a6"
    assert len(d["rows"])==2 and not d["skipped"]
    assert all(not r["selection"]["qualified"] for r in d["rows"])
