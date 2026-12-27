"""Portable CPU-only guard for the immutable negative edge-phase T4 result.

The isolated candidate remains on its measured commit; this archive guard
never imports candidate CUDA code or executes a new measurement. The full
original source-pinned validator was independently run on the recovered bytes.
"""
import hashlib
import json
import math
from pathlib import Path
import statistics
import unittest

from evaluation.native_cuda_budget_long_plan import admission, condition_spec

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "evaluation" / "results"
REPORT = "native_cuda_edge_phase_learning_long_t4_qc.json"
MANIFEST = "native_cuda_edge_phase_learning_long_t4_provenance.json"
COMMIT = "625c21f63010ef48e8aee9983b1d6f97eb97c1f0"
TREE = "3d1ee641627f5e53a4912364a268b88ee8ae6564"
RAW_SHA = "f27240a67aaf631b3216bc1838bfc4b2d0f5820c93ca14340870440a0a552731"
META_SHA = "7380267e90d5073c132e447130c328ad0dfb8bf11fea237528f1692563789edf"
SPEC = condition_spec(65536, 1024)
KINDS = ("base", "edge_phase")
BASE_BLOBS = {
    "evaluation/native_cuda_budget_long_benchmark.py": "29e2d81ec827c01a2f20efaf929c83bed31afaa0",
    "evaluation/native_cuda_budget_long_plan.py": "7d4758793108f40f1a9bb249226fd6bc7ce4301a",
    "evaluation/native_cuda_dynamic_projection.py": "df753f9e6bfd3d5e6603d36e1eea8bcd553c1bb0",
    "evaluation/native_cuda_learning_chunk.py": "230c1a831b5d4b47cf229a6de1998c5031e1eba5",
    "evaluation/native_incoming_circuit.py": "fe49bb4cab64e69d5923f1805d45e8f528f743fd",
}
ISOLATED_BLOBS = {
    "evaluation/native_cuda_edge_phase_learning_benchmark.py": "9fa7c928c3c7736362de97b853f7f66dbd5e1013",
    "evaluation/native_cuda_edge_phase_learning_builder.py": "204487fb19d3f1156ec4677890a783fee06a2846",
    "evaluation/native_cuda_edge_phase_learning_circuit.py": "0b0aae8739fc172159a329071afd936d78dd5452",
    "evaluation/native_cuda_edge_phase_learning_plan.py": "a374f960201f1351dfff6013dcaf00155341c8d5",
    "evaluation/native_cuda_edge_phase_wrap.py": "83c8708f849d6703b940df82346478e57aa1b4c4",
    "tests/test_native_cuda_edge_phase_learning.py": "d25b710b27e74e8099b67b0108bab1603a3be5d6",
    "tests/test_native_cuda_edge_phase_learning_plan.py": "2f2c1a827a6b88e214a30ff699eb3dc234c7b1f9",
}
BLOBS = BASE_BLOBS | ISOLATED_BLOBS
SOURCE_BLOBS = {Path(p).name: v for p, v in BASE_BLOBS.items()} | {
    Path(p).name: v for p, v in ISOLATED_BLOBS.items()
    if p.endswith(("_builder.py", "_circuit.py", "_wrap.py"))
}
MODULES = {"base": "connectome_native_cuda_learning_chunk_v1_active",
           "edge_phase": "connectome_native_cuda_learning_chunk_v1_active_edge_phase_wrap"}
COMMANDS = ("edge-phase-plan", "strict-preflight", "edge-phase-cuda", "bounded-run", "report-gates")


def ordinary_bytes(path):
    if path.is_symlink() or not path.is_file():
        raise ValueError("missing or nonregular archived bytes: " + str(path))
    return path.read_bytes()


def git_blob(raw):
    return hashlib.sha1(b"blob " + str(len(raw)).encode() + b"\0" + raw).hexdigest()


def verify_base_sources(root):
    if {p: git_blob(ordinary_bytes(root / p)) for p in BASE_BLOBS} != BASE_BLOBS:
        raise ValueError("existing pinned baseline source bytes changed")


def check_admission(p):
    if p.get("allowed") is not True or p != admission(
            SPEC, p["original_plan"], p["host_available_bytes"],
            p["cuda_free_bytes"], p["cuda_total_bytes"]):
        raise ValueError("unchanged strict measured-free memory admission required")


def read_evidence(raw, meta):
    if len(raw) != 4912 or hashlib.sha256(raw).hexdigest() != RAW_SHA:
        raise ValueError("actual raw report bytes changed")
    if len(meta) != 3325 or hashlib.sha256(meta).hexdigest() != META_SHA:
        raise ValueError("actual original receipt bytes changed")
    r, m = json.loads(raw), json.loads(meta)
    kind = "native_cuda_edge_phase_learning_long_v1"
    if (m.get("commit") != COMMIT or m.get("tree") != TREE or m.get("status") != "finished"
            or m.get("experiment_kind") != kind or m.get("verified_git_blobs") != BLOBS
            or m.get("condition") != SPEC or m.get("profile") is not False
            or m.get("deadline_seconds") != 900 or r.get("kind") != kind or r.get("status") != "complete"
            or r.get("condition") != SPEC or r.get("source_blobs") != SOURCE_BLOBS
            or r.get("native_modules") != MODULES or r.get("profile_requested") is not False
            or r.get("deadline_seconds") != 900):
        raise ValueError("unexpected, incomplete or stacked archived source/condition")
    env = r["environment"]
    if (m.get("device") != "Tesla T4" or env.get("cuda_device_name") != "Tesla T4"
            or env.get("device_type") != "cuda" or env.get("cuda_available") is not True
            or env.get("pytorch") != m.get("torch") or m.get("cuda") != "13.0"
            or env.get("github_sha") is not None or env.get("github_run_id") is not None
            or env.get("mps_available") is not False):
        raise ValueError("not the described actual external Tesla T4 capture")
    commands = m["commands"]
    if tuple(c["name"] for c in commands) != COMMANDS or any(
            type(c["exit"]) is not int or c["exit"] != 0 or not math.isfinite(c["seconds"])
            or c["seconds"] <= 0 or len(c["log_sha256"]) != 64
            or any(ch not in "0123456789abcdef" for ch in c["log_sha256"]) for c in commands):
        raise ValueError("incomplete actual captured prerequisite commands")
    check_admission(m["early_memory_preflight"])
    check_admission(r["preflight"])
    n, e, t, c = (SPEC[k] for k in ("neurons", "edges", "steps", "chunk"))
    expected = dict(compared_spike_positions=n*t, compared_analog_positions=4*n*t,
                    native_chunks=t//c, reference_tiles=t//64,
                    native_signed_outputs_and_checkpoint="passed", base_restore="passed",
                    edge_phase_restore="passed", independent_reference="passed",
                    candidate_reference_via_exact_native="passed", spike_mismatches=0,
                    spikes=7471104, changed_batch_edges=839325, checkpoint_tensor_bytes=16252928,
                    max_native_pair_trace_bytes=2*n*c*17, max_native_reference_trace_bytes=n*(c+64)*17)
    v = r["validation"]
    if any(v.get(k) != value for k, value in expected.items()):
        raise ValueError("incomplete signed/checkpoint/restore/reference validation")
    threshold = {"spikes": 29126, "spike_mismatches": 0, "max_abs_voltage_error": 0.0, "checkpoint": "passed"}
    if r["threshold"] != {k: threshold for k in KINDS}:
        raise ValueError("archived threshold result changed")
    if r.get("source_level_delay_modulo_opportunities") != dict(
            original_per_step=e, candidate_per_step=0, logical_removed_over_horizon=e*t):
        raise ValueError("incorrect logical opportunity count")
    if r["native_calls"] != {k: dict(steps=t*5, chunks=5*(t//c), last_dispatches=4*c+c//8, host_calls=1)
                             for k in KINDS}:
        raise ValueError("unexpected dispatch accounting")
    if r["sample_orders"] != [list(KINDS if i % 2 == 0 else KINDS[::-1]) for i in range(5)]:
        raise ValueError("invalid paired timing order")
    samples = r["samples_seconds"]
    if set(samples) != set(KINDS) or any(len(values) != 5 or any(
            type(x) not in (int, float) or not math.isfinite(x) or x <= 0 for x in values)
            for values in samples.values()):
        raise ValueError("five valid matched timing pairs required")
    rates = {k: t/statistics.median(samples[k]) for k in KINDS}
    ratios = [a/b for a,b in zip(samples["base"], samples["edge_phase"], strict=True)]
    qualified = statistics.median(ratios) >= 1.05 and sum(v > 1 for v in ratios) >= 4
    if (r["steps_s"] != rates or r["paired_ratios"] != ratios or r["screen_qualified"] is not qualified
            or qualified or sum(v > 1 for v in ratios) != 3 or rates["edge_phase"] >= rates["base"]):
        raise ValueError("actual negative result must remain unqualified")
    return r, m


class ActualT4EdgePhaseNegativeEvidenceTests(unittest.TestCase):
    def test_exact_actual_negative_archive(self):
        r, _ = read_evidence(ordinary_bytes(RESULTS / REPORT), ordinary_bytes(RESULTS / MANIFEST))
        verify_base_sources(ROOT)
        self.assertIs(r["screen_qualified"], False)
        self.assertAlmostEqual(r["steps_s"]["base"], 1086.0181963918776)
        self.assertAlmostEqual(r["steps_s"]["edge_phase"], 1077.8236243082358)
        self.assertAlmostEqual(100*(r["steps_s"]["edge_phase"]/r["steps_s"]["base"]-1), -0.7545520057460342)
        self.assertAlmostEqual(100*(statistics.median(r["paired_ratios"])-1), 0.143052116953446)

    def test_mutated_or_normalized_archive_refused(self):
        raw, meta = ordinary_bytes(RESULTS / REPORT), ordinary_bytes(RESULTS / MANIFEST)
        for a,b in ((raw+b"\n", meta), (raw, meta+b"\n"), (raw.replace(b'"screen_qualified": false', b'"screen_qualified": true'), meta), (raw.replace(b"\n", b"\r\n"), meta), (raw,meta.replace(b"\n", b"\r\n"))):
            with self.assertRaises(ValueError):
                read_evidence(a,b)


if __name__ == "__main__":
    unittest.main()
