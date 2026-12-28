"""Historical artificial-only tiny evidence; never import/execute archived candidate."""
import ast
from fractions import Fraction
from hashlib import sha256
import json
from pathlib import Path
import re
import unittest

BASE = (Path(__file__).resolve().parents[1] / "data" / "empirical" /
        "human_patchseq" / "archive" / "rational_contact_time_tiny_qualification")
AGGREGATE_SHA256 = "2257e003a0d2f288486c4d5c2fe44769dc1d75cf0c50c34a90b31b8263618f29"

def read(name):
    return json.loads((BASE / name).read_bytes())

def digest(name):
    return sha256((BASE / name).read_bytes()).hexdigest()


class TestRationalContactTinyArchive(unittest.TestCase):
    def test_immutable_historical_bytes(self):
        self.assertEqual(digest("aggregate.json"), AGGREGATE_SHA256)
        h = read("aggregate.json")["historical_provenance"]["exact_archived_files"]
        self.assertEqual(len(h), 10)
        for name, facts in h.items():
            with self.subTest(name=name):
                data = (BASE / name).read_bytes()
                self.assertEqual(len(data), facts["bytes"])
                self.assertEqual(sha256(data).hexdigest(), facts["sha256"])
                for token in (b"/workspace/", b"/home/agent/", b"/opt/codex/",
                              b"human-noise-", b"libfile_", b"Sentinel_",
                              b"Traceback (most recent call last)"):
                    self.assertNotIn(token, data)

    def test_exact_receipt_linkage_and_all_17_passed(self):
        a = read("aggregate.json")
        t = a["tiny"]
        r = read("rational_tiny_result.json")
        w = read("rational_tiny_watchdog_receipt.json")
        s = read("rational_tiny_started.json")
        self.assertEqual((r["expected_tests"], r["executed"], r["passed"],
                          r["failed"], r["errors"], r["skipped"], r["not_executed"]),
                         (17, 17, 17, 0, 0, 0, 0))
        self.assertEqual((t["defined"], t["executed"], t["passed"],
                          t["failed"], t["errors"], t["skipped"], t["not_executed"]),
                         (17, 17, 17, 0, 0, 0, 0))
        self.assertEqual(r["outcome"], "TINY_PASS_SYNTHETIC_ONLY")
        self.assertEqual(t["outcome"], r["outcome"])
        self.assertTrue(w["tiny_pass"])
        self.assertEqual(w["exit_code"], 0)
        self.assertTrue(w["one_attempt_consumed"])
        self.assertTrue(s["one_attempt_only"])
        self.assertTrue(r["no_fallback_or_rerun"])
        self.assertEqual(w["result_sha256"], digest("rational_tiny_result.json"))
        self.assertEqual(w["freeze_sha256"], s["freeze_sha256"])
        self.assertEqual(w["freeze_sha256"], a["historical_provenance"]["tiny_freeze_sha256"])
        self.assertTrue(t["tiny_qualification"])
        text = (BASE / "rational_tiny_test_output.txt").read_text(encoding="utf-8")
        names = re.findall(r"^(test_\S+) \(test_rational_streamed_synthetic\.RationalTiny\.\1\) \.\.\. ok$",
                           text, re.MULTILINE)
        self.assertEqual(len(names), 17)
        self.assertEqual(len(set(names)), 17)
        self.assertEqual(names, t["passed_test_methods"])
        self.assertIn("Ran 17 tests in 1.919s", text)
        self.assertIn("\nOK\n", text)
        self.assertNotIn("FAILED (", text)
        # Static parse of inert text only; no imports or compiled candidate.
        tree = ast.parse((BASE / "rational_tiny_tests.py.txt").read_text(encoding="utf-8"))
        definitions = {n.name for n in ast.walk(tree)
                       if isinstance(n, ast.FunctionDef) and n.name.startswith("test_")}
        self.assertEqual(definitions, set(names))

    def test_contact_assertions_and_exact_positive_remainder(self):
        a = read("aggregate.json")
        toy = a["synthetic_contact_toy"]
        self.assertEqual(toy["contact_event_ticks"], [2000000, 6000000, 10000000])
        self.assertEqual(toy["contact_events"], 3)
        self.assertEqual(toy["accepted_segments"], 4)
        self.assertTrue(toy["third_contact_exactly_interior"])
        self.assertTrue(toy["third_event_rounds_to_base_right_endpoint_tick"])
        self.assertTrue(toy["fourth_positive_remainder_consumed"])
        self.assertFalse(toy["prior_status5_branch_proven"])
        self.assertIn(toy["test_method"], a["tiny"]["passed_test_methods"])
        self.assertIn(toy["witness_test_method"], a["tiny"]["passed_test_methods"])
        rem = toy["positive_rational_remainder_ms"]
        self.assertEqual(Fraction.from_float(toy["predeclared_primary_h_ms"])-Fraction(1,100),
                         Fraction(rem["numerator"], rem["denominator"]))
        self.assertGreater(Fraction(rem["numerator"], rem["denominator"]), 0)
        source = (BASE / "rational_tiny_tests.py.txt").read_text(encoding="utf-8")
        tree = ast.parse(source)
        methods = {n.name: ast.get_source_segment(source, n) for n in ast.walk(tree)
                   if isinstance(n, ast.FunctionDef) and n.name in
                   (toy["test_method"], toy["witness_test_method"])}
        self.assertIn("assert_array_equal(ev,[2_000_000,6_000_000,10_000_000])",
                      methods[toy["test_method"]])
        self.assertIn("assertEqual(n,4)", methods[toy["test_method"]])
        self.assertIn("self.assertEqual(signs[-1],1)", methods[toy["witness_test_method"]])
        self.assertIn("Fraction.from_float(.01)-Fraction(1,100)",
                      methods[toy["witness_test_method"]])

    def test_resource_caps_only_tiny(self):
        a = read("aggregate.json")
        s = a["resources"]
        r = read("rational_tiny_result.json")
        w = read("rational_tiny_watchdog_receipt.json")
        self.assertEqual((s["CPU_cap_s"], s["wall_cap_s"], s["RSS_cap_KiB"]),
                         (120,120,131072))
        self.assertEqual(s["CPU_s"], r["CPU_s"])
        self.assertEqual(s["worker_wall_s"], r["worker_wall_s"])
        self.assertEqual(s["worker_peak_RSS_KiB"], r["peak_RSS_KiB"])
        self.assertEqual(s["watchdog_wall_s"], w["wall_seconds"])
        self.assertEqual(s["watchdog_peak_RSS_KiB"], w["watchdog_peak_RSS_KiB"])
        self.assertIsNone(w["watchdog_reason"])
        self.assertTrue(s["one_CPU_thread"])
        self.assertLessEqual(s["CPU_s"], s["CPU_cap_s"])
        self.assertLessEqual(s["watchdog_wall_s"], s["wall_cap_s"])
        self.assertLessEqual(s["watchdog_peak_RSS_KiB"], s["RSS_cap_KiB"])
        self.assertTrue(s["tiny_attempt_caps_passed"])
        self.assertFalse(s["full_resource_feasibility"])
        self.assertFalse(s["throughput_measured"])

    def test_priors_unchanged_and_no_full_or_biological_claims(self):
        a = read("aggregate.json")
        prior = a["prior_abstentions"]
        self.assertTrue(prior["prior_results_unchanged"])
        self.assertEqual(prior["prior_absolute_tiny"],
                         {"tests_defined":10,"passed":4,"failure_status":2,"qualification":False})
        self.assertEqual(prior["prior_relative_tiny"],
                         {"tests_defined":13,"passed":5,"failure_status":5,
                          "qualification":False,"failure_branch_observed":False})
        self.assertEqual(prior["prior_finer_full_numerical_guard"],
                         {"paired_pass":5,"paired_total":8,"qualification":False})
        for key in ("actual_fit","biological_validation","model_promotion",
                    "live_runtime_changed","default_changed","gate_relaxation",
                    "prior_status5_branch_observed","resource_probe_included"):
            self.assertFalse(a["claims"][key])
        for key in ("source_values_read","holdout_response_values_read"):
            self.assertEqual(a["claims"][key], 0)
        for key in ("full_numerical_guard_executed","full_numerical_qualification",
                    "tiny_resource_stress_started","full_stress_started"):
            self.assertFalse(a["tiny"][key])
        r = read("rational_tiny_result.json")
        self.assertFalse(r["full_stress_started"])
        self.assertFalse(r["tiny_resource_stress_started"])
        self.assertFalse(r["actual_fit"])
        self.assertEqual(r["source_values_read"], 0)
        self.assertEqual(r["holdout_response_values_read"], 0)
        m = a["method_contract"]
        self.assertEqual((m["primary_dt_ms"],m["finer_dt_ms"],
                          m["max_events_per_base_interval"],m["max_segments"]),
                         (.01,.005,4,8))
        self.assertTrue(m["full_guard_test_method_is_only_tiny_logic_check"])
        self.assertTrue(m["rational_numerical_time_not_exact_SDE_or_physical_contact"])


if __name__ == "__main__":
    unittest.main()
