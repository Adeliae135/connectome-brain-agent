"""Immutable artificial-only negative evidence; never import historical code."""
from hashlib import sha256
import json
import math
from pathlib import Path
import unittest

ARCHIVE = (Path(__file__).resolve().parents[1] / "data" / "empirical" /
           "human_patchseq" / "archive" / "event_localized_native_abstentions")
AGGREGATE_SHA256 = "f90bb1941728e1e033ea77273809dc8e91169dda81739ba5bcb38e1713a0eddf"

def read(name):
    return json.loads((ARCHIVE / name).read_bytes())

def digest(name):
    return sha256((ARCHIVE / name).read_bytes()).hexdigest()


class TestEventLocalizedNativeAbstentions(unittest.TestCase):
    def test_exact_historical_bytes(self):
        self.assertEqual(digest("aggregate.json"), AGGREGATE_SHA256)
        historical = read("aggregate.json")["historical_provenance"]["exact_archived_files"]
        self.assertEqual(len(historical), 18)
        for name, facts in historical.items():
            with self.subTest(name=name):
                data = (ARCHIVE / name).read_bytes()
                self.assertEqual(len(data), facts["bytes"])
                self.assertEqual(sha256(data).hexdigest(), facts["sha256"])
                for token in (b"/workspace/", b"/home/agent/", b"/opt/codex/",
                              b"human-noise-", b"libfile_", b"Sentinel_",
                              b"Traceback (most recent call last)"):
                    self.assertNotIn(token, data)

    def test_absolute_original_abstention(self):
        summary = read("aggregate.json")["absolute_tiny"]
        receipt = read("absolute_tiny_abstention_receipt.json")
        self.assertEqual(receipt["status"], "ABSTAIN_TINY_FAIL_FAST")
        self.assertEqual(receipt["error"], "event-localized C nonqualification status 2")
        self.assertEqual(receipt["error_test"], summary["error_test"])
        for key in ("tests_defined", "tests_executed", "passed",
                    "failed_or_error", "not_executed", "observed_exit_code"):
            self.assertEqual(receipt[key], summary[key])
        self.assertEqual((summary["tests_defined"], summary["tests_executed"],
                          summary["passed"], summary["failed_or_error"],
                          summary["not_executed"]), (10, 5, 4, 1, 5))
        self.assertEqual(summary["passed"] + summary["failed_or_error"],
                         summary["tests_executed"])
        self.assertEqual(summary["tests_executed"] + summary["not_executed"],
                         summary["tests_defined"])
        self.assertEqual(summary["failure_status"], 2)
        self.assertEqual(receipt["observed_exit_code"], 1)
        self.assertTrue(receipt["attempt_consumed"])
        self.assertTrue(receipt["no_gate_relaxation"])
        self.assertFalse(receipt["rerun"])
        self.assertFalse(receipt["tiny_resource_stress_started"])
        self.assertFalse(receipt["full_stress_started"])
        self.assertEqual(receipt["source_values_read"], 0)
        self.assertEqual(receipt["holdout_response_values_read"], 0)
        self.assertFalse(receipt["actual_fit"])

    def test_status2_separate_observed_branch_no_promotion(self):
        a = read("aggregate.json")
        s = a["absolute_diagnostic"]
        d = read("absolute_diagnostic_observation.json")
        w = read("absolute_diagnostic_watchdog_receipt.json")
        started = read("absolute_diagnostic_started.json")
        self.assertEqual(d["outcome"], "STATUS2_BRANCH_REPRODUCED_OBSERVATION_ONLY")
        self.assertEqual(d["failure_status"], 2)
        self.assertEqual(d["failure_status"], s["failure_status"])
        self.assertEqual(d["diagnostic"]["tag"], s["tag"])
        self.assertEqual(s["tag"], "no_hit_endpoint_nonfinite_or_at_above_cut")
        self.assertEqual((d["diagnostic"]["lane"], d["diagnostic"]["step"],
                          d["diagnostic"]["segment"]), (3, 400, 2))
        self.assertEqual((s["synthetic_lane_zero_based"], s["base_step"], s["segment"]),
                         (3, 400, 2))
        self.assertEqual(d["diagnostic"]["overflow"], 0)
        values = dict(d["diagnostic"]["values_hex"])
        self.assertEqual(len(values), len(d["diagnostic"]["values_hex"]))
        v = {k: float.fromhex(h) for k, h in values.items()}
        self.assertTrue(all(math.isfinite(x) for x in v.values()))
        self.assertLess(v["V"], v["cut"])
        self.assertEqual(v["stageV"], v["cut"])
        self.assertEqual(v["vn"], v["cut"])
        self.assertEqual(v["hit"], 0.)
        self.assertLess(v["P1"], 0.)
        self.assertEqual((v["A"] + v["B"]) + v["D"], v["P1"])
        self.assertEqual((v["V"] + v["B"]) + v["A"], v["vn"])
        self.assertFalse(s["hit"])
        self.assertTrue(s["endpoint_polynomial_negative"])
        self.assertTrue(s["stage_equals_cut"])
        self.assertTrue(s["reconstructed_voltage_equals_cut"])
        self.assertEqual(w["result_sha256"], digest("absolute_diagnostic_observation.json"))
        self.assertEqual(w["freeze_sha256"], started["freeze_sha256"])
        self.assertEqual(w["freeze_sha256"],
                         a["historical_provenance"]["absolute_observation_freeze_sha256"])
        self.assertTrue(started["one_attempt_only"])
        self.assertTrue(w["one_attempt_consumed"])
        self.assertTrue(w["bounded_completed_diagnostic"])
        self.assertEqual(w["exit_code"], 0)
        self.assertTrue(s["watchdog_exit_zero_means_observation_only"])
        self.assertTrue(s["instrumented_copy_not_original_branch_proof"])
        self.assertFalse(s["numerical_qualification"])
        self.assertFalse(d["correction_applied"])
        self.assertFalse(d["full_suite_executed"])
        self.assertFalse(d["full_stress_started"])
        self.assertFalse(d["actual_fit"])
        self.assertEqual(d["source_values_read"], 0)
        self.assertEqual(d["holdout_response_values_read"], 0)
        self.assertEqual(w["watchdog_peak_RSS_KiB"], s["watchdog_peak_RSS_KiB"])
        self.assertEqual(w["wall_seconds"], s["watchdog_wall_s"])
        self.assertLessEqual(s["watchdog_peak_RSS_KiB"], s["RSS_cap_KiB"])
        self.assertLessEqual(s["watchdog_wall_s"], s["wall_cap_s"])
        self.assertLessEqual(s["CPU_s"], s["CPU_cap_s"])

    def test_relative_tiny_abstention_not_localized(self):
        a = read("aggregate.json")
        s = a["threshold_relative_tiny"]
        r = read("relative_tiny_abstention_receipt.json")
        w = read("relative_tiny_watchdog_receipt.json")
        started = read("relative_tiny_started.json")
        self.assertEqual((r["expected_tests"], r["executed"], r["passed"],
                          r["errors"], r["not_executed"]), (13, 6, 5, 1, 7))
        self.assertEqual((s["tests_defined"], s["tests_executed"], s["passed"],
                          s["errors"], s["not_executed"]), (13, 6, 5, 1, 7))
        self.assertEqual(r["passed"]+r["errors"]+r["failed"]+r["skipped"], r["executed"])
        self.assertEqual(r["executed"]+r["not_executed"], r["expected_tests"])
        self.assertEqual(r["outcome"], "TINY_ABSTAIN_FAIL_FAST")
        self.assertEqual(s["failure_status"], 5)
        self.assertEqual(s["error_test"], "test_06_relative_drift_precontact_and_reset_constant_toy")
        self.assertFalse(s["status5_branch_observed"])
        self.assertFalse(s["numerical_qualification"])
        self.assertTrue(a["historical_provenance"]["relative_failure_status_from_private_transcript"])
        self.assertTrue(r["no_fallback_or_rerun"])
        self.assertFalse(r["tiny_resource_stress_started"])
        self.assertFalse(r["full_stress_started"])
        self.assertFalse(r["actual_fit"])
        self.assertEqual(r["source_values_read"], 0)
        self.assertEqual(r["holdout_response_values_read"], 0)
        self.assertEqual(w["freeze_sha256"], started["freeze_sha256"])
        self.assertEqual(w["freeze_sha256"],
                         a["historical_provenance"]["relative_tiny_freeze_sha256"])
        self.assertEqual(w["result_sha256"], digest("relative_tiny_abstention_receipt.json"))
        self.assertEqual(w["exit_code"], 1)
        self.assertFalse(w["tiny_pass"])
        self.assertTrue(w["one_attempt_consumed"])
        self.assertEqual(w["watchdog_reason"], None)
        self.assertEqual(w["watchdog_peak_RSS_KiB"], s["watchdog_peak_RSS_KiB"])
        self.assertEqual(w["wall_seconds"], s["watchdog_wall_s"])
        self.assertLessEqual(s["watchdog_peak_RSS_KiB"], s["RSS_cap_KiB"])
        self.assertLessEqual(s["watchdog_wall_s"], s["wall_cap_s"])
        self.assertLessEqual(s["CPU_s"], s["CPU_cap_s"])

    def test_no_full_guard_or_biological_qualification(self):
        a = read("aggregate.json")
        self.assertEqual(a["prior_finer_guard"]["paired_pass"], 5)
        self.assertEqual(a["prior_finer_guard"]["paired_total"], 8)
        self.assertFalse(a["prior_finer_guard"]["strict_qualification"])
        for key in ("actual_fit", "biological_validation", "model_promotion",
                    "full_numerical_guard_executed_for_either",
                    "full_resource_feasibility_for_either",
                    "strict_numerical_qualification_for_either",
                    "threshold_relaxation", "live_runtime_changed"):
            self.assertFalse(a["claims"][key])
        self.assertEqual(a["claims"]["source_values_read"], 0)
        self.assertEqual(a["claims"]["holdout_response_values_read"], 0)
        h = a["static_hypothesis"]
        self.assertTrue(h["rational_boundary_hypothesis_only"])
        self.assertTrue(h["predicted_events_are_not_observations"])
        self.assertFalse(h["status5_cause_assigned"])
        self.assertFalse(h["diagnostic_status5_run"])
        self.assertEqual(h["ideal_contact_times_ms"], [.002, .006, .01])


if __name__ == "__main__":
    unittest.main()
