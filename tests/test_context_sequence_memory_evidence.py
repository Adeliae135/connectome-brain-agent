"""Pinned independent CPU report equals deterministic benchmark rerun."""
import hashlib,json
from pathlib import Path
from evaluation.context_sequence_memory_benchmark import run
def test_pinned_context_memory_report():
    raw=(Path(__file__).resolve().parents[1]/"evaluation/results/context_sequence_memory_qc.json").read_bytes()
    assert hashlib.sha256(raw).hexdigest()=="80b7c76d10c9e2a4ca83e3adb8d5babddeeab0d593ff95992e810188e63ee408"
    assert json.loads(raw)==run()
