"""Pinned evidence from free M4 Pro CircleCI pipeline 369 (PR #480)."""
import hashlib
import json
from pathlib import Path

from evaluation.native_metal_ragged_long import validate_report

RESULTS = Path(__file__).resolve().parents[1] / "evaluation" / "results"


def test_archived_ragged_long_m4pro_evidence():
    report_path = RESULTS / "native_metal_ragged_long_dictionary_m4pro_qc.json"
    manifest_path = RESULTS / "native_metal_ragged_long_dictionary_m4pro_manifest.json"
    report_raw, manifest_raw = report_path.read_bytes(), manifest_path.read_bytes()
    assert hashlib.sha256(report_raw).hexdigest() == "733285f479e7da689bf3ed4c3e2f3b20b611c5d37de01624d264cb133791a76c"
    assert hashlib.sha256(manifest_raw).hexdigest() == "fab0058418fb10332abdf6f6ab524936447796d237bfa46b33f75e665fc889af"
    report, manifest = json.loads(report_raw), json.loads(manifest_raw)
    validate_report(report, 262144)
    assert manifest == {
        "source_head": "16a75a3b5bba345a64d0ab919fdb3b2f0bc762aa",
        "source_tree": "3cbf1a6b6c2a40c61733c104eec343fa5c4c622f",
        "circle_workflow": "a0fe0222-95be-4d0c-94c8-13d90c8e24e5",
        "circle_build_num": "19",
        "circle_branch": "adelie/circleci-m4pro-ragged-long-dictionary",
        "cpu": "Apple M4 Pro (Virtual)",
        "memsize": 30064771072,
        "logical_cpu_count": 6,
    }
    assert report["selection"] == {"selected": "base", "qualified": False, "min_gain": 1.05, "min_wins": 4}
    assert report["paired"]["long"]["faster_pairs"] == 5
    assert report["parity"]["base"]["spike_mismatches"] == report["parity"]["long"]["spike_mismatches"] == 0
