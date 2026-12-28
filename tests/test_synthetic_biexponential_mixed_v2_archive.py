"""Immutable mixed-state v2 one-shot result, not a live-source freeze."""
import hashlib
import json
from pathlib import Path
import unittest

BASE = Path(__file__).resolve().parents[1] / "docs" / "archive"
ARCHIVE = BASE / "synthetic_biexponential_mixed_v2"
V1 = BASE / "synthetic_biexponential_conductance_v1"
HASHES = {'run_once.py.txt': 'baeed21e44ec2bbaec0e4ef8b9c035f74beba6be1234cf4a476430fd7c914207', 'freeze_manifest.json': '3c381130edc44b9583d4fd4506e4d5eaf148cb8fde80e6591c9d526fa908b464', 'one_shot_machine_receipt.json': 'ca7659d4914f52bcf7a8d89051852f48e6ab63f46c90898a7ade96af9e92f2a4', 'qualification_summary.json': '0f5648a49f4eb7d62c0968f647bd31e764a6aed80f26b4391f56a0b72fe80ebe'}

class TestSyntheticBiexponentialMixedV2Archive(unittest.TestCase):
    def test_exact_frozen_historical_bytes(self):
        for name, expected in HASHES.items():
            with self.subTest(name=name):
                self.assertEqual(hashlib.sha256((ARCHIVE / name).read_bytes()).hexdigest(),
                                 expected)

    def test_mixed_pass_does_not_promote_failed_v1_or_biology(self):
        result = json.loads((ARCHIVE / "one_shot_machine_receipt.json").read_bytes())
        summary = json.loads((ARCHIVE / "qualification_summary.json").read_bytes())
        prior = json.loads((V1 / "one_shot_machine_receipt.json").read_bytes())
        self.assertTrue(result["qualified_synthetic"])
        self.assertTrue(result["freeze_unchanged"])
        self.assertFalse(prior["qualified_synthetic"])
        self.assertEqual(prior["failures"], 2)
        self.assertEqual(result["prior_numerical_abstention_freeze_sha256"],
                         prior["freeze_manifest_sha256"])
        self.assertEqual(result["state_dtype"], "float64")
        self.assertEqual(result["output_dtypes"], ["float32", "float64"])
        self.assertFalse(result["true_float32_state_qualified"])
        self.assertFalse(summary["true_float32_state_qualified"])
        self.assertEqual(summary["state_dtype"], "float64")
        self.assertEqual(summary["coefficient_dtype"], "float64")
        self.assertEqual(summary["current_calculation_dtype"], "float64")
        self.assertEqual(summary["prior_v1_qualification"], "numerical_abstention")
        for key in ("raw_data_read", "empirical_fit", "biological_validation"):
            self.assertFalse(result[key])
            self.assertFalse(summary[key])
        for key in ("prior_v1_rerun_performed", "default_changed", "tolerances_changed",
                    "live_runtime_parity_tested"):
            self.assertFalse(summary[key])
        self.assertFalse(result["live_runtime_dispatch_changed"])

    def test_complete_arms_and_original_tolerances(self):
        result = json.loads((ARCHIVE / "one_shot_machine_receipt.json").read_bytes())
        summary = json.loads((ARCHIVE / "qualification_summary.json").read_bytes())
        frozen = json.loads((ARCHIVE / "freeze_manifest.json").read_bytes())
        prior_frozen = json.loads((V1 / "freeze_manifest.json").read_bytes())
        self.assertEqual(frozen["tests"], prior_frozen["tests"])
        self.assertEqual(frozen["resource_caps"], prior_frozen["resource_caps"])
        self.assertEqual(frozen["precision"]["state_dtype"], "float64")
        self.assertFalse(frozen["precision"]["true_float32_state"])
        self.assertTrue(frozen["precision"]["v1_output_envelope_conserved"])
        self.assertEqual(result["tests_run"], 7)
        self.assertEqual(result["failures"], 0)
        self.assertEqual(result["errors"], 0)
        self.assertEqual(result["skips"], 0)
        self.assertEqual(summary["test_methods"],
                         {"run": 7, "pass": 7, "fail": 0, "errors": 0, "skips": 0})
        self.assertEqual(summary["full_suite_exit_code"], 0)
        self.assertEqual(summary["qualification"], "mixed_state_numerical_pass")
        for name in ("convolution_arms", "isolated_impulse_arms"):
            arm = summary[name]
            self.assertEqual((arm["predeclared"], arm["complete_pass"], arm["abstain"]),
                             (18, 18, 0))
        n = (sum(round(frozen["tests"]["duration_ms"] / dt) + 1
                 for dt in frozen["tests"]["timesteps_ms"])
             * len(frozen["tests"]["taus_ms"]) * len(frozen["precision"]["output_dtypes"]))
        self.assertEqual(n, 16818)
        self.assertEqual(summary["convolution_arms"]["conductance_allclose_elements_checked"], 2*n)
        self.assertEqual(summary["convolution_arms"]["current_allclose_elements_checked"], 2*n)
        self.assertEqual(summary["isolated_impulse_arms"]["first_channel_allclose_elements_checked"], n)
        self.assertEqual(summary["isolated_impulse_arms"]["quiet_channel_exact_elements_checked"], n)
        self.assertEqual(summary["isolated_impulse_arms"]["finite_grid_area_checks"], 18)
        for output in ("float32", "float64"):
            self.assertEqual(summary["tolerances"][output+"_output"],
                             frozen["tests"][output])
        self.assertTrue(summary["resource_gate_passed"])
        self.assertLessEqual(result["max_rss_bytes"], frozen["resource_caps"]["rss_bytes"])
        self.assertLessEqual(result["elapsed_s"], frozen["resource_caps"]["wall_s"])

if __name__ == "__main__":
    unittest.main()
