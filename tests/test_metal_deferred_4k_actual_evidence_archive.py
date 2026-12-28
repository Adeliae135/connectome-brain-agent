"""Archive the original actual #566 receipt; pure CPU checks, never execute MPS."""
import copy
import hashlib
import json
from pathlib import Path
import unittest

ROOT = Path(__file__).resolve().parents[1]
REPORT = ROOT / "evaluation/results/native_metal_deferred_4k_qualification_566_qc.json"
REPORT_BYTES = 24_394
REPORT_SHA256 = "87c0b3528b38963b9c226d2cb0cf22c1d0ecb5f58dafaf5df83e8b1e8d97989e"
REPORT_BLOB = "aa315df55db98d0cee5832a01f893015b8bc68e9"
REVIEWED_COMMIT = "b3ff1b0280f1ab3adb82439946f63f84a8f61f02"
REVIEWED_TREE = "a6fccc3e3862578c9c5f0bcb1732964a44cdae3e"
REVIEWED_PLAN_SHA256 = "5c50e4f1760809ef385b14a1f982fdf2541d7d20892c5c63b5ae3486eb2f591b"
REVIEWED_RUNNER_SHA256 = "07618e9e75b169d6536df2d6492888bc3aa3cf8cd785ab4b0eab0a12a61a075e"
SOURCE_SET_SHA256 = "19127e2734ccddbba4f306187cf04d9976183ada2c194c797444cce2ed624639"


def read_receipt(raw):
    """Only the job's original bounded report qualifies as this archive."""
    if (len(raw) != REPORT_BYTES or hashlib.sha256(raw).hexdigest() != REPORT_SHA256
            or hashlib.sha1(b"blob " + str(len(raw)).encode() + b"\0" + raw).hexdigest() != REPORT_BLOB):
        raise ValueError("original #566 report digest or length differs")
    return json.loads(raw)

def source_set_digest(report):
    return hashlib.sha256(json.dumps(report["source_blobs"], sort_keys=True,
                                     separators=(",", ":")).encode()).hexdigest()


def live_source_drift(report, *, read_bytes=Path.read_bytes):
    """Detect changed live source without invalidating a historical receipt."""
    drift = []
    for path, want in report["source_blobs"].items():
        try:
            raw = read_bytes(ROOT / path)
            actual = hashlib.sha1(b"blob " + str(len(raw)).encode() + b"\0" + raw).hexdigest()
        except OSError:
            actual = None
        if actual != want:
            drift.append(path)
    for path, want in (
        ("evaluation/metal_deferred_4k_qualification_plan.py", REVIEWED_PLAN_SHA256),
        ("evaluation/native_metal_deferred_4k_qualification.py", REVIEWED_RUNNER_SHA256),
    ):
        try:
            actual = hashlib.sha256(read_bytes(ROOT / path)).hexdigest()
        except OSError:
            actual = None
        if actual != want:
            drift.append(path)
    return tuple(drift)


def existing_reviewed_plan(report, *, read_bytes=Path.read_bytes):
    """Only load the original validator when the exact live sources remain."""
    if live_source_drift(report, read_bytes=read_bytes):
        return None
    from evaluation import metal_deferred_4k_qualification_plan as plan
    if (hashlib.sha256(Path(plan.__file__).read_bytes()).hexdigest() != REVIEWED_PLAN_SHA256
            or report["source_blobs"] != plan.SOURCE_BLOBS):
        raise RuntimeError("loaded validator does not match the exact #565 source")
    return plan


def totals(rows):
    return (
        sum(row["plan"]["steps"] for row in rows),
        sum(row["compared_spike_positions"] for row in rows),
        sum(row["compared_analog_positions"] for row in rows),
        sum(row["baseline_native_dispatches"] for row in rows),
        sum(row["candidate_native_dispatches"] for row in rows),
        sum(row["candidate_receipt"]["fused_integrations"] for row in rows),
    )


class ActualDeferred4KEvidenceArchive(unittest.TestCase):
    def test_original_receipt_identity_and_scope(self):
        report = read_receipt(REPORT.read_bytes())
        self.assertEqual(report["schema"], "native_metal_deferred_4k_qualification_v1")
        self.assertEqual(report["status"], "complete_4k_correctness_only")
        checkout = {
            "commit": REVIEWED_COMMIT, "tree": REVIEWED_TREE,
            "status_porcelain": "",
            "reviewed_adapter_ancestor": True, "reviewed_main_merge_ancestor": True,
        }
        self.assertEqual(report["checkout_before"], checkout)
        self.assertEqual(report["checkout_after"], checkout)
        self.assertEqual(report["expected_checkout"], {"commit": REVIEWED_COMMIT, "tree": REVIEWED_TREE})
        self.assertEqual(report["runner_sha256"], REVIEWED_RUNNER_SHA256)
        self.assertEqual(report["plan_sha256"], REVIEWED_PLAN_SHA256)
        self.assertEqual(len(report["source_blobs"]), 53)
        self.assertEqual(source_set_digest(report), SOURCE_SET_SHA256)
        self.assertIs(report["actual_mps"], True)
        for key in ("performance_measured", "qualified_65k", "default_promoted"):
            self.assertIs(report[key], False)
        self.assertEqual(report["environment"]["cpu_brand_observed"], "Apple M1 (Virtual)")
        self.assertEqual(report["environment"]["machine"], "arm64")

    def test_live_original_gate_only_while_exact_sources_remain(self):
        original = read_receipt(REPORT.read_bytes())
        plan = existing_reviewed_plan(original)
        if plan is None:
            self.skipTest("live source changed; historic archive unchanged, no new qualification")
        plan.verify_sources(ROOT)
        self.assertIs(plan.validate_complete(original), True)
        for key, value in (("actual_mps", False), ("qualified_65k", True),
                           ("default_promoted", True), ("status", "blocked_memory"),
                           ("performance_measured", True)):
            invalid = copy.deepcopy(original)
            invalid[key] = value
            with self.assertRaises(RuntimeError):
                plan.validate_complete(invalid)
        invalid = copy.deepcopy(original)
        invalid["cases"]["main_0"]["candidate_receipt"]["unknown_native_calls"] = 1
        with self.assertRaises(RuntimeError):
            plan.validate_complete(invalid)

    def test_future_source_drift_does_not_invalidate_or_requalify_archive(self):
        raw = REPORT.read_bytes()
        original = read_receipt(raw)
        changed = "core/dynamics/heterogeneous_adex_circuit.py"
        def simulated_future_read(path):
            if path == ROOT / changed:
                return b"legitimately revised source"
            return path.read_bytes()
        self.assertIn(changed, live_source_drift(original, read_bytes=simulated_future_read))
        self.assertIsNone(existing_reviewed_plan(original, read_bytes=simulated_future_read))
        self.assertEqual(source_set_digest(read_receipt(raw)), SOURCE_SET_SHA256)
        with self.assertRaisesRegex(ValueError, "original #566 report"):
            read_receipt(raw + b"\n")

    def test_exact_dispatch_and_comparison_denominators(self):
        report = read_receipt(REPORT.read_bytes())
        rows = report["cases"]
        self.assertEqual(totals([rows["main_0"], rows["main_1"]]),
                         (128, 524_288, 2_097_152, 402, 292, 110))
        self.assertEqual(totals(list(rows.values())),
                         (209, 856_064, 3_424_256, 663, 489, 174))
        self.assertEqual(totals([v for k, v in rows.items() if k != "main_restored_replay"]),
                         (145, 593_920, 2_375_680, 462, 343, 119))
        for row in rows.values():
            self.assertIs(row["native_outputs_checkpoint_exact"], True)
            self.assertIs(row["mps_synchronized"], True)
            self.assertEqual(row["candidate_receipt"]["unknown_native_calls"], 0)
        self.assertEqual(sum(row["compared_spike_positions"] for name, row in rows.items()
                             if name != "main_restored_replay"), 593_920)
        for name in ("main_0", "main_1", "late_final_zero", "late_final_reward"):
            row = rows[name]
            self.assertEqual(row["reference_spike_mismatches"], 0)
            self.assertIs(row["reference_checkpoint_parity"], True)
            self.assertEqual(row["reference_errors"]["baseline"], row["reference_errors"]["candidate"])
        self.assertEqual(sum(rows[name]["independent_reference_tiles"] for name in
                             ("main_0", "main_1", "late_final_zero", "late_final_reward")), 8)
        for side in ("baseline", "candidate"):
            self.assertEqual(report["threshold"][side]["spikes"], 1_820)
            self.assertEqual(report["threshold"][side]["spike_mismatches"], 0)
            self.assertEqual(report["threshold"][side]["max_abs_voltage_error"], 0.0)

    def test_restore_learning_and_poison_receipts(self):
        report = read_receipt(REPORT.read_bytes())
        disk = report["disk_restore"]
        for side in ("baseline", "candidate"):
            self.assertEqual(disk[side]["payload_bytes"], 1_116_930)
            self.assertIs(disk[side]["verified"], True)
            self.assertIs(disk[side]["decoded_sections_bitwise"], True)
        self.assertNotEqual(disk["baseline"]["payload_sha256"], disk["candidate"]["payload_sha256"])
        self.assertIs(report["cases"]["main_restored_replay"]["restored_vs_live_bitwise"], True)
        self.assertEqual(report["changed_exc_edges"], 52_392)
        self.assertEqual(report["inhibitory_weight_changes"], 0)
        self.assertEqual(report["signed_zero_initial_pending_positions"], 32_768)
        self.assertEqual(report["cases"]["late_final_zero"]["last_step_spikes"], 4_096)
        self.assertEqual(report["fault"]["receipt"]["attempted_native_calls"], 0)
        self.assertEqual(report["fault"]["receipt"]["unknown_native_calls"], 0)
        self.assertIs(report["fault"]["poisoned"], True)
        self.assertIs(report["fault"]["retry_refused_without_dispatch"], True)
        for key in ("preflight_initial", "candidate_construction_preflight",
                    "fault_preflight", "fault_construction_preflight"):
            self.assertEqual(report[key]["required_bytes"], 3_356_491_776)
            self.assertEqual(report[key]["baseline"]["native_state_limit"], 10_000_000)
            preflight = report[key]
            baseline = preflight["baseline"]
            self.assertIs(preflight["allowed"], True)
            self.assertIs(baseline["allowed"], True)
            self.assertIs(baseline["state_allowed"], True)
            self.assertEqual(preflight["adapter_additional_host_reserve_bytes"], 1_048_576)
            self.assertEqual(baseline["required_bytes"], 3_355_443_200)
            self.assertEqual(baseline["native_state_elements"], 217_088)
            available = min(baseline["host_available_bytes"],
                            baseline["mps_recommended_bytes"] - baseline["mps_driver_allocated_bytes"])
            self.assertGreaterEqual(available, preflight["required_bytes"])

    def test_archive_tampering_and_ineligible_report_are_refused(self):
        raw = REPORT.read_bytes()
        for different in (raw[:-1], raw + b"\n", raw.replace(b'"actual_mps": true', b'"actual_mps": false', 1)):
            with self.assertRaisesRegex(ValueError, "original #566 report"):
                read_receipt(different)
        # A syntactically valid JSON mutation is also rejected independently
        # of the live validator.
        changed = read_receipt(raw)
        changed["default_promoted"] = True
        with self.assertRaisesRegex(ValueError, "original #566 report"):
            read_receipt(json.dumps(changed).encode())


if __name__ == "__main__":
    unittest.main()
