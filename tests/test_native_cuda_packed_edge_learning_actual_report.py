"""Archive-only standard-library guard for the immutable unqualified T4 screen.

No imports from candidate/runtime code or current-main source dependency.
The historical source blobs are pinned in the actual capture and are
not required to exist in the checkout containing this evidence.
"""
import hashlib
import json
import math
from pathlib import Path
import statistics
import unittest

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "evaluation" / "results"
REPORT = "native_cuda_packed_edge_learning_long_t4_qc.json"
MANIFEST = "native_cuda_packed_edge_learning_long_t4_provenance.json"
RAW_SHA = "9a1a954e0972c0e8be490c8b124a1444a46add6d88572ec4cdbfd3fcdc2b97ff"
META_SHA = "6319e284ea8691904f9a1b0523fed451c1f4808c51f829e60a5a836ee9ba9d5f"
COMMIT = "300014ce74fa528484c3caa6d7d42c73aef99582"
TREE = "990c3c9c621ec4df3fc3cee8a6f008ee4cc35ab4"
KIND = "native_cuda_packed_edge_learning_long_v1"
N, E, T, C, TILE = 65536, 1048576, 1024, 512, 64
MIN_RATIO, MIN_WINS = 1.05, 4
SPEC = dict(neurons=N, edges=E, steps=T, chunk=C, reference_tile=TILE,
            learning="competitive", dtype="float32", allow_131k=False)
KINDS = ("base", "packed_edge")
MODULES = dict(base="connectome_native_cuda_learning_chunk_v1_active",
               packed_edge="connectome_native_cuda_learning_chunk_v1_active_packed_edge_metadata")
COMMANDS = ("packed-edge-plan", "strict-preflight", "packed-edge-cuda",
            "bounded-run", "report-gates")
BLOBS = {
    "core/execution/prepared_heterogeneous_circuit.py": "8445756e0846bda7d20be29759bc52af1ca4f2ed",
    "evaluation/native_cuda_budget_long_benchmark.py": "29e2d81ec827c01a2f20efaf929c83bed31afaa0",
    "evaluation/native_cuda_budget_long_plan.py": "7d4758793108f40f1a9bb249226fd6bc7ce4301a",
    "evaluation/native_cuda_dynamic_projection.py": "df753f9e6bfd3d5e6603d36e1eea8bcd553c1bb0",
    "evaluation/native_cuda_learning_chunk.py": "230c1a831b5d4b47cf229a6de1998c5031e1eba5",
    "evaluation/native_cuda_packed_edge.py": "50915121c2a6f84d1c8b9fddb2bd1f4da32dd215",
    "evaluation/native_cuda_packed_edge_layout.py": "4eb1af7c8ebff00db844ce39315d7496554dafdc",
    "evaluation/native_cuda_packed_edge_learning_benchmark.py": "40b58244309f8ace8f5297128f32380eb10dd837",
    "evaluation/native_cuda_packed_edge_learning_builder.py": "69224c79afd3cda9d3006e27b796b6d7228e6a65",
    "evaluation/native_cuda_packed_edge_learning_circuit.py": "89cf5945a167bcb897aeb216fc6abf344eee6d6a",
    "evaluation/native_cuda_packed_edge_learning_plan.py": "bf6b9b767d5db795d3a8d1a37594ee69752b8265",
    "evaluation/native_incoming_circuit.py": "fe49bb4cab64e69d5923f1805d45e8f528f743fd",
    "tests/test_native_cuda_packed_edge_learning.py": "3aa790c32e2a09e5477cd4c039d518d2908f38f7",
    "tests/test_native_cuda_packed_edge_learning_plan.py": "77bbe3a4d150e4b6947eb5fdfc2b8485192a8f37",
}
SOURCE_BLOBS = {
    p.removeprefix("evaluation/"): v for p, v in BLOBS.items()
    if p.startswith("evaluation/") and not p.endswith((
        "/native_cuda_packed_edge_learning_benchmark.py",
        "/native_cuda_packed_edge_learning_plan.py",
    ))
}
SOURCE_BLOBS["../core/execution/prepared_heterogeneous_circuit.py"] = BLOBS[
    "core/execution/prepared_heterogeneous_circuit.py"]


def ordinary_bytes(path):
    if path.is_symlink() or not path.is_file():
        raise ValueError("missing/nonregular archived file")
    return path.read_bytes()


def require(condition, message):
    if not condition:
        raise ValueError(message)


def admission(p, encoding):
    # Replicate the original pinned #527 conservative formula and independent
    # extra encoding reserve; do not reduce measured-free admission.
    old_h = N * T * 12 + N * C * 17 * 4 + E * 256 + 512 * 1024**2
    old_d = N * T * 8 + N * C * 17 * 4 + E * 192 + 512 * 1024**2
    original = dict(native_state_elements=3*E + 5*N,
                    native_state_limit=10_000_000,
                    state_allowed=True,
                    host_estimate_bytes=old_h, device_estimate_bytes=old_d)
    extra = dict(second_layout=256*E, second_native_trace=17*N*C,
                 reference_tile=17*N*TILE, strict_headroom=1024**3)
    h, d, total = (p[k] for k in ("host_available_bytes", "cuda_free_bytes", "cuda_total_bytes"))
    need_h, need_d = old_h + sum(extra.values()), old_d + sum(extra.values())
    require(0 < original["native_state_elements"] <= original["native_state_limit"]
            and p["original_plan"] == original
            and p["original_plan"]["state_allowed"] is True
            and p["additional_reserve"] == extra
            and all(type(x) is int and x > 0 for x in (h, d, total))
            and d <= total and p["host_required_bytes"] == need_h
            and p["cuda_required_bytes"] == need_d
            and p["allowed"] is True and h >= need_h and d >= need_d,
            "original strict measured-free admission changed")
    width = 256*E
    require(encoding == dict(additional_host_bytes=width,
                             additional_cuda_bytes=width, allowed=True)
            and encoding["allowed"] is True
            and h >= need_h + width and d >= need_d + width
            and need_h + width == 6144655360 and need_d + width == 5809111040,
            "additional encoding reserve changed or not admitted")


def read_evidence(raw, meta):
    require(len(raw) == 5309 and hashlib.sha256(raw).hexdigest() == RAW_SHA,
            "actual raw report bytes changed")
    require(len(meta) == 3673 and hashlib.sha256(meta).hexdigest() == META_SHA,
            "actual original receipt bytes changed")
    r, m = json.loads(raw), json.loads(meta)
    require(m.get("commit") == COMMIT and m.get("tree") == TREE
            and m.get("experiment_kind") == KIND and m.get("status") == "finished"
            and m.get("verified_git_blobs") == BLOBS
            and m.get("condition") == SPEC and m.get("profile") is False
            and m.get("deadline_seconds") == 900
            and r.get("kind") == KIND and r.get("status") == "complete"
            and r.get("condition") == SPEC and r.get("source_blobs") == SOURCE_BLOBS
            and r.get("native_modules") == MODULES and r.get("profile_requested") is False
            and "budget_profile" not in r and "blocker" not in r
            and r.get("deadline_seconds") == 900,
            "unexpected, incomplete or stacked historical source or condition")
    env = r["environment"]
    require(m["device"] == env["cuda_device_name"] == "Tesla T4"
            and env["device_type"] == "cuda" and env["cuda_available"] is True
            and m["torch"] == env["pytorch"] == "2.14.1+cu130"
            and m["cuda"] == "13.0" and env["python"] == "3.13.18"
            and env["github_sha"] is None and env["github_run_id"] is None
            and env["mps_available"] is False,
            "unexpected actual external CUDA environment")
    commands = m["commands"]
    require(tuple(c["name"] for c in commands) == COMMANDS
            and all(type(c["exit"]) is int and c["exit"] == 0
                    and type(c["seconds"]) in (int, float)
                    and math.isfinite(c["seconds"]) and c["seconds"] > 0
                    and len(c["log_sha256"]) == 64
                    and all(ch in "0123456789abcdef" for ch in c["log_sha256"])
                    for c in commands)
            and next(c["seconds"] for c in commands if c["name"] == "bounded-run") <= 950,
            "incomplete actual captured prerequisite commands")
    admission(m["early_memory_preflight"], m["early_extra_memory_preflight"])
    admission(r["preflight"], r["encoding_admission"])
    v = r["validation"]
    expected = dict(compared_spike_positions=N*T, compared_analog_positions=4*N*T,
                    native_chunks=T//C, reference_tiles=T//TILE,
                    native_signed_outputs_and_checkpoint="passed",
                    base_restore="passed", packed_edge_restore="passed",
                    independent_reference="passed", candidate_reference_via_exact_native="passed",
                    spike_mismatches=0, spikes=7471104, changed_batch_edges=839325,
                    checkpoint_tensor_bytes=16252928,
                    max_native_pair_trace_bytes=2*N*C*17,
                    max_native_reference_trace_bytes=N*(C+TILE)*17)
    require(all(v.get(k) == value for k, value in expected.items()),
            "incomplete signed/checkpoint/restore/reference validation")
    errors = v["max_abs_trace_errors"]
    require(set(errors) == {"voltage_mV", "adaptation_pA",
                            "excitatory_current_pA", "inhibitory_current_pA"}
            and all(type(x) in (int, float) and math.isfinite(x) and x >= 0
                    for x in errors.values()), "invalid reference errors")
    threshold = dict(spikes=29126, spike_mismatches=0,
                     max_abs_voltage_error=0.0, checkpoint="passed")
    require(r["threshold"] == {k: threshold for k in KINDS},
            "archived threshold outcome changed")
    require(r["logical_update_metadata_width"] == dict(
            baseline_bytes_per_edge=25, candidate_bytes_per_edge=8,
            logical_byte_width_difference_over_horizon=17*E*T,
            persistent_extra_bytes=0), "descriptor width evidence changed")
    require(r["native_calls"] == {k: dict(steps=5*T, chunks=5*(T//C),
                last_dispatches=4*C+C//8, host_calls=1) for k in KINDS},
            "unexpected dispatch accounting")
    require(r["sample_orders"] == [list(KINDS if i % 2 == 0 else KINDS[::-1])
                                   for i in range(5)], "invalid paired timing order")
    samples = r["samples_seconds"]
    require(set(samples) == set(KINDS) and all(len(values) == 5
              and all(type(x) in (int, float) and math.isfinite(x) and x > 0
                      for x in values) for values in samples.values()),
            "five valid matched timing pairs required")
    rates = {k: T/statistics.median(samples[k]) for k in KINDS}
    ratios = [a/b for a, b in zip(samples["base"], samples["packed_edge"], strict=True)]
    wins = sum(x > 1 for x in ratios)
    median = statistics.median(ratios)
    qualified = median >= MIN_RATIO and wins >= MIN_WINS
    require(r["steps_s"] == rates and r["paired_ratios"] == ratios
            and r["screen_qualified"] is qualified and not qualified
            and median < MIN_RATIO and wins == 5 and rates["packed_edge"] > rates["base"],
            "historical subthreshold positive-speed result must remain unqualified")
    return r, m


class ActualT4PackedEdgeNegativeEvidenceTests(unittest.TestCase):
    def test_exact_actual_nonqualified_archive(self):
        r, _ = read_evidence(ordinary_bytes(RESULTS / REPORT),
                             ordinary_bytes(RESULTS / MANIFEST))
        self.assertIs(r["screen_qualified"], False)
        self.assertAlmostEqual(r["steps_s"]["base"], 1029.247301387181)
        self.assertAlmostEqual(r["steps_s"]["packed_edge"], 1079.4832464362823)
        self.assertAlmostEqual(statistics.median(r["paired_ratios"]), 1.0488084301813518)
        self.assertEqual(sum(x > 1 for x in r["paired_ratios"]), 5)

    def test_mutated_or_normalized_archive_refused(self):
        raw, meta = ordinary_bytes(RESULTS / REPORT), ordinary_bytes(RESULTS / MANIFEST)
        for a, b in (
            (raw+b"\n", meta), (raw, meta+b"\n"),
            (raw.replace(b'"screen_qualified": false', b'"screen_qualified": true'), meta),
            (raw.replace(b"\n", b"\r\n"), meta),
            (raw, meta.replace(b"\n", b"\r\n")),
        ):
            with self.subTest():
                with self.assertRaises(ValueError):
                    read_evidence(a, b)


if __name__ == "__main__":
    unittest.main()
