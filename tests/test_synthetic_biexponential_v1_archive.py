"""Guard inert historical synthetic numerical-abstention evidence.

Never import or execute the archived failed candidate, or pin live source.
"""
import hashlib
import json
from pathlib import Path
import unittest

ARCHIVE = (Path(__file__).resolve().parents[1] / "docs" / "archive"
           / "synthetic_biexponential_conductance_v1")
HASHES = {'synthetic_biexponential_conductance_fixture.py.txt': '8566bdcedd4a03365a0c34628439a5a27b3c89940802a943c6faf9454d6d033a', 'test_synthetic_biexponential_conductance_fixture.py.txt': 'f54c42d2496d7d35b8f4797bdf2ba47b2b0c1f61962034b257b19e3d04a3b62c', 'PROSPECTIVE_PROTOCOL.md': 'fee3242eeb81cae7e4f79ff12e82f699172a92cc76c6ea131af72375803e9d9e', 'run_once.py.txt': 'ff818c900e7c2020a3b312125f7f99a4008aa4ada7354cb1b04200ffb87e6b3e', 'freeze_manifest.json': '97ef9e21fc8e91964cbbccf3795537a03d4bb450a7dedbf81dde6cbc7ab96f6c', 'one_shot_machine_receipt.json': '10152186cf236130a3729e6edafd3c66bf8e0e30578bf9afbf78eccf9f4fae1d', 'failure_summary.json': 'f56e5b83297fa0dc835b626b77a9c665c531d262b3686e0342121222d493556e'}

class TestSyntheticBiexponentialV1Archive(unittest.TestCase):
    def test_exact_inert_historical_bytes(self):
        for name, expected in HASHES.items():
            with self.subTest(name=name):
                self.assertEqual(hashlib.sha256((ARCHIVE / name).read_bytes()).hexdigest(),
                                 expected)

    def test_negative_qualification_not_promoted(self):
        result = json.loads((ARCHIVE / "one_shot_machine_receipt.json").read_bytes())
        summary = json.loads((ARCHIVE / "failure_summary.json").read_bytes())
        self.assertFalse(result["qualified_synthetic"])
        self.assertTrue(result["freeze_unchanged"])
        self.assertEqual(result["tests_run"], 7)
        self.assertEqual(result["failures"], 2)
        self.assertEqual(result["errors"], 0)
        self.assertEqual(result["skips"], 0)
        self.assertEqual(summary["test_methods"],
                         {"run": 7, "pass": 5, "fail": 2, "errors": 0, "skips": 0})
        self.assertEqual(summary["full_suite_exit_code"], 1)
        self.assertEqual(summary["qualification"], "numerical_abstention")
        for key in ("raw_data_read", "empirical_fit", "biological_validation"):
            self.assertFalse(result[key])
            self.assertFalse(summary[key])
        for key in ("rerun_performed", "default_changed", "tolerances_changed",
                    "live_runtime_parity_tested"):
            self.assertFalse(summary[key])
        self.assertFalse(result["live_runtime_dispatch_changed"])

    def test_failed_arms_and_unreached_assertions_remain_explicit(self):
        summary = json.loads((ARCHIVE / "failure_summary.json").read_bytes())
        self.assertEqual(summary["failed_configuration"],
                         {"dtype": "float32", "rise_ms": 2., "decay_ms": 20.,
                          "dt_ms": 0.05, "rtol": 1e-5, "atol": 1e-6})
        for arm in ("convolution", "isolated_impulse"):
            s = summary[arm]
            self.assertEqual(s["predeclared_arms"], 18)
            self.assertEqual(s["complete_pass_arms"], 17)
            self.assertEqual(s["abstain_arms"], 1)
            self.assertEqual(s["complete_pass_arms"] + s["abstain_arms"],
                             s["predeclared_arms"])
        conv = summary["convolution"]
        impulse = summary["isolated_impulse"]
        self.assertEqual((conv["conductance_mismatches"],
                          conv["conductance_comparisons_in_failed_arm"]), (966, 3202))
        self.assertEqual((impulse["conductance_mismatches"],
                          impulse["conductance_comparisons_in_failed_arm"]), (1003, 1601))
        self.assertFalse(conv["current_assertion_failed_arm_reached"])
        self.assertFalse(impulse["subsequent_assertions_in_failed_arm_reached"])

if __name__ == "__main__":
    unittest.main()
