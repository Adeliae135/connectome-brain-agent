"""Mandatory portable CPU guard for the actual, byte-pinned T4 single-pass report.

This regression validates stored evidence only. It never allocates CUDA,
compiles CUDA extensions, changes defaults, or fetches anything from the network.
"""
import hashlib
import json
import math
from pathlib import Path
import statistics
import unittest

from evaluation.native_cuda_budget_long_plan import admission
from evaluation.native_cuda_single_pass_learning_plan import SPEC, SOURCE_BLOBS, validate_report

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "evaluation" / "results"
REPORT = "native_cuda_single_pass_learning_long_t4_qc.json"
MANIFEST = "native_cuda_single_pass_learning_long_t4_provenance.json"
MEASURED_COMMIT = "6de5af867758fd8b578c420a4c4796f957f18a55"
MEASURED_TREE = "631473336e19d1a09a55ba337da8f9e91b3b5db3"
RAW_SHA = "9199d90685a8382ed3abc9974aa6e427e5766f6e926b5de649047ac1002eb3bc"
MANIFEST_SHA = "25c4b4ed20c286be4e6e12c668a04a53460536a4c86a131a8df149d10ff48dcd"
BLOBS = {
    "evaluation/native_cuda_budget_long_benchmark.py": "29e2d81ec827c01a2f20efaf929c83bed31afaa0",
    "evaluation/native_cuda_budget_long_plan.py": "7d4758793108f40f1a9bb249226fd6bc7ce4301a",
    "evaluation/native_cuda_dynamic_projection.py": "df753f9e6bfd3d5e6603d36e1eea8bcd553c1bb0",
    "evaluation/native_cuda_learning_chunk.py": "230c1a831b5d4b47cf229a6de1998c5031e1eba5",
    "evaluation/native_cuda_single_pass_learning_benchmark.py": "c7499415e15db3736e82d7a361690f0cafb6d055",
    "evaluation/native_cuda_single_pass_learning_builder.py": "6bdf07181d4aec96247b28dd8e683baef9f087ba",
    "evaluation/native_cuda_single_pass_learning_circuit.py": "b5c28149a7fb48be285314ca2b7bc837dcef5330",
    "evaluation/native_cuda_single_pass_learning_plan.py": "2b6de744106abbe87ff32987a3b9ba69cc8fbd2f",
    "evaluation/native_cuda_single_pass_learning_projection.py": "1dc9885d28dba4fd0b2588c65893159083b58c04",
    "evaluation/native_incoming_circuit.py": "fe49bb4cab64e69d5923f1805d45e8f528f743fd",
    "tests/test_native_cuda_single_pass_learning_plan.py": "eb637ec8f19811378ece39d6e966986927903f17",
    "tests/test_native_cuda_single_pass_learning_projection.py": "11b8a1e3a331ead14018f9d58a5d0b09edaedf7e",
}


def sha256(raw):
    return hashlib.sha256(raw).hexdigest()


def git_blob(raw):
    return hashlib.sha1(b"blob " + str(len(raw)).encode() + b"\0" + raw).hexdigest()


def ordinary_bytes(path):
    if path.is_symlink() or not path.is_file():
        raise ValueError("missing or nonregular actual evidence/source: " + str(path))
    return path.read_bytes()


def verify_source(root):
    observed = {p: git_blob(ordinary_bytes(root / p)) for p in BLOBS}
    if observed != BLOBS:
        raise ValueError("source differs from measured pinned bytes")
    # The eight paths asserted by the original benchmark must match exactly
    # those same runtime blobs, not a separately edited validation baseline.
    if {p: BLOBS["evaluation/" + p] for p in SOURCE_BLOBS} != SOURCE_BLOBS:
        raise ValueError("benchmark source-pin map changed")


def read_evidence(raw, manifest):
    if len(raw) != 4903 or sha256(raw) != RAW_SHA:
        raise ValueError("raw actual report bytes changed")
    if len(manifest) != 3300 or sha256(manifest) != MANIFEST_SHA:
        raise ValueError("capture manifest bytes changed")
    r, m = json.loads(raw), json.loads(manifest)
    if (m.get("commit") != MEASURED_COMMIT or m.get("tree") != MEASURED_TREE
            or m.get("status") != "finished" or m.get("verified_git_blobs") != BLOBS
            or m.get("condition") != SPEC or m.get("profile") is not False
            or m.get("deadline_seconds") != 900):
        raise ValueError("recorded measured source/condition changed")
    env = r["environment"]
    if (m.get("device") != "Tesla T4" or env.get("cuda_device_name") != "Tesla T4"
            or env.get("device_type") != "cuda" or env.get("cuda_available") is not True
            or env.get("pytorch") != m.get("torch") or m.get("cuda") != "13.0"
            or env.get("github_sha") is not None or env.get("github_run_id") is not None
            or env.get("mps_available") is not False):
        raise ValueError("capture is not the described external actual Tesla T4")
    expected_steps = ["single-pass-plan", "strict-preflight", "single-pass-cuda", "bounded-run", "report-gates"]
    commands = m["commands"]
    if [c["name"] for c in commands] != expected_steps or any(
            type(c["exit"]) is not int or c["exit"] != 0 or not math.isfinite(c["seconds"])
            or c["seconds"] <= 0 or len(c["log_sha256"]) != 64
            or any(k not in "0123456789abcdef" for k in c["log_sha256"]) for c in commands):
        raise ValueError("incomplete actual-run commands")
    # First measured preflight was before actual correctness/benchmark. The
    # original completed report retains a second independently checked gate.
    p = m["early_memory_preflight"]
    if p["allowed"] is not True or p != admission(
            SPEC, p["original_plan"], p["host_available_bytes"], p["cuda_free_bytes"], p["cuda_total_bytes"]):
        raise ValueError("missing original actual-free memory admission")
    if r["deadline_seconds"] != 900 or validate_report(r) is not True or r["screen_qualified"] is not True:
        raise ValueError("original benchmark qualification failed")
    for t in r["threshold"].values():
        if t != {"spikes": 29126, "spike_mismatches": 0, "max_abs_voltage_error": 0.0, "checkpoint": "passed"}:
            raise ValueError("measured threshold case changed")
    v = r["validation"]
    if (v["spikes"] != 7471104 or v["changed_batch_edges"] != 839325
            or v["checkpoint_tensor_bytes"] != 16252928):
        raise ValueError("unexpected measured full-learning state/activity")
    ratios = r["paired_ratios"]
    if (statistics.median(ratios) < 1.05 or sum(x > 1 for x in ratios) < 4
            or r["steps_s"]["single_pass"] / r["steps_s"]["base"] < 1.05):
        raise ValueError("archived actual result is not qualified")
    return r, m


class ActualT4SinglePassEvidenceTests(unittest.TestCase):
    def test_actual_report_and_exact_measured_sources(self):
        r, m = read_evidence(ordinary_bytes(RESULTS / REPORT), ordinary_bytes(RESULTS / MANIFEST))
        verify_source(ROOT)
        self.assertEqual(sum(x > 1 for x in r["paired_ratios"]), 4)
        self.assertAlmostEqual(r["steps_s"]["base"], 1033.0316719440057)
        self.assertAlmostEqual(r["steps_s"]["single_pass"], 1097.1235971380565)
        self.assertEqual(r["logical_key_reads_per_step"], {
            "nested_reads": 1476148, "single_pass_reads": 1048576, "logical_reads_avoided": 427572})

    def test_normalized_or_changed_archive_bytes_refused(self):
        raw, manifest = ordinary_bytes(RESULTS / REPORT), ordinary_bytes(RESULTS / MANIFEST)
        for a, b in ((raw + b"\n", manifest), (raw, manifest + b"\n")):
            with self.assertRaises(ValueError):
                read_evidence(a, b)


if __name__ == "__main__":
    unittest.main()
