"""Immutable transport-loss and short synthetic checkpoint records only."""
import hashlib
import json
from pathlib import Path
import unittest

ROOT = Path(__file__).resolve().parents[1]
PINS = {
    "evaluation/fixtures/independent_adaptive_19s_synthetic.json":
        (2135, "23e151a02c50a53928755198a277d29e3b38d0f2c4d06627d468cf09d20edd15"),
    "evaluation/results/human_noise_adaptive_long_transport_receipt.json":
        (4431, "eacf3be066c14c4d01d88bfcb1691e640db1aab14e551a0160d325eea6bcb94b"),
    "evaluation/results/human_noise_adaptive_checkpoint_synthetic.json":
        (2096, "4b108eec121aa1608d31bad761195c191274604a1fc67748cfa7dfb6f429515d"),
    "evaluation/results/human_noise_adaptive_checkpoint_root_posix.json":
        (1234, "261080ded0b55de457fd9e9ecaa126988f88ba9175b21442f94d85f23e6c49f8"),
}


def read_verified(path):
    size, expected = PINS[path]
    target = ROOT / path
    if target.is_symlink() or not target.is_file():
        raise ValueError("missing regular evidence file")
    raw = target.read_bytes()
    if len(raw) != size or hashlib.sha256(raw).hexdigest() != expected:
        raise ValueError("synthetic evidence bytes changed")
    return json.loads(raw)


class CheckpointEvidenceArchiveTests(unittest.TestCase):
    def test_transport_lost_is_not_scientific_failure_or_pass(self):
        fixture = read_verified("evaluation/fixtures/independent_adaptive_19s_synthetic.json")
        r = read_verified("evaluation/results/human_noise_adaptive_long_transport_receipt.json")
        self.assertEqual(fixture["origin"], "synthetic")
        self.assertEqual(fixture["horizon_ms"], 19000)
        self.assertEqual(fixture["samples"], 950000)
        self.assertEqual(r["fixture"]["sha256"],
                         PINS["evaluation/fixtures/independent_adaptive_19s_synthetic.json"][1])
        self.assertEqual(r["status"], "transport_lost_after_confirmed_candidate_no_finer_result")
        self.assertTrue(r["confirmed_candidate"]["candidate_complete"])
        self.assertEqual(r["confirmed_candidate"]["events"], 210)
        self.assertEqual(r["confirmed_candidate"]["rhs_calls"], 30546230)
        self.assertIsNone(r["finer"]["events"])
        self.assertIsNone(r["finer"]["rhs_calls"])
        self.assertIsNone(r["finer"]["ordered_event_displacement_ms"])
        self.assertIsNone(r["finer"]["full_common_voltage_rmse_mV"])
        self.assertTrue(r["transport"]["original_output_unavailable"])
        self.assertEqual(r["transport"]["same_original_command_matches"], 0)
        self.assertTrue(r["no_retry"] and r["no_threshold_change"] and r["no_real_source_access"])
        self.assertFalse(any(r["qualification"].values()))

    def test_local_disk_pass_does_not_claim_rollback_persistence(self):
        prior = read_verified("evaluation/results/human_noise_adaptive_checkpoint_synthetic.json")
        root = read_verified("evaluation/results/human_noise_adaptive_checkpoint_root_posix.json")
        self.assertEqual(prior["status"], "short_in_memory_parity_verified_filesystem_unverified")
        self.assertEqual(prior["unit_tests"]["skipped"], 1)
        self.assertEqual(root["original_child_receipt_sha256"],
                         PINS["evaluation/results/human_noise_adaptive_checkpoint_synthetic.json"][1])
        self.assertEqual(root["original_root_writable_test"]["passed"], 6)
        self.assertEqual(root["scoped_hardening_root_test"]["passed"], 8)
        self.assertEqual(root["scoped_hardening_root_test"]["skipped"], 0)
        self.assertFalse(root["numeric_algorithm_changed"])
        comparison = prior["actual_development_fixture"]["comparison"]
        for key in ("events_bitwise", "common_voltage_bitwise", "final_state_bitwise",
                    "rhs_bitwise", "original_deadline_preserved", "candidate_receipt_saved_before_finer"):
            self.assertTrue(comparison[key])
        self.assertEqual(comparison["total_rhs"], comparison["original_total_rhs"])
        self.assertFalse(any(root[key] for key in (
            "provider_vm_rollback_persistence_verified", "external_durable_store_implemented",
            "real_source_allowed", "full_19s_execution_allowed", "real_calibration_qualified")))
        self.assertTrue(root["no_long_rerun"] and root["no_model_promotion"])


if __name__ == "__main__":
    unittest.main()
