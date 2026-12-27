"""CPU-only checks for immutable synthetic numerical evidence, not a replay."""
import hashlib
import json
from pathlib import Path
import unittest

ROOT = Path(__file__).resolve().parents[1]
FILES = {
    "evaluation/fixtures/independent_adaptive_1s_synthetic.json": (
        1416, "e9c46ea324c6d15279ff85865f37182cb6d2dd0ecbc6751844a6b7a381fc679d"),
    "evaluation/results/human_noise_rk4_synthetic_stress.json": (
        2461, "8fd25b10e70f2a303ddde2ff1e34756c07fa387705e05c778cf2998225621f6c"),
    "evaluation/results/human_noise_adaptive_reference_synthetic.json": (
        3517, "e7339ac884412dcfc60d1e7b7d7fc1d570225d598da9849bdf4981d9c19193cd"),
}


def immutable_json(path):
    size, digest = FILES[path]
    file = ROOT / path
    if not file.is_file() or file.is_symlink():
        raise ValueError("missing regular archive")
    raw = file.read_bytes()
    if len(raw) != size or hashlib.sha256(raw).hexdigest() != digest:
        raise ValueError("immutable synthetic evidence changed")
    return json.loads(raw)


class HumanNoiseNumericalArchiveTests(unittest.TestCase):
    def test_negative_rk4_remedy_not_qualified(self):
        report = immutable_json("evaluation/results/human_noise_rk4_synthetic_stress.json")
        self.assertEqual(report["status"], "numerical_remedy_not_qualified")
        self.assertTrue(report["synthetic_only"] and report["no_real_source_access"])
        self.assertTrue(report["no_fit"] and report["no_model_promotion"])
        self.assertFalse(report["retune_or_repeat"])
        self.assertEqual(report["passed_fixtures"], 1)
        self.assertEqual(report["total_fixtures"], 2)
        gates = report["predeclared"]
        self.assertEqual(gates["max_ordered_difference_ms"], .5)
        self.assertEqual(gates["max_full_voltage_rmse_mV"], .5)
        result = report["actual_heldout_synthetic_result"]
        self.assertFalse(result["all_fixtures_pass"])
        self.assertTrue(result["final"]["chopped_chirp"]["numerically_eligible"])
        self.assertFalse(result["final"]["modulated_pulse_bursts"]["numerically_eligible"])
        self.assertEqual(result["final"]["modulated_pulse_bursts"]["abstention"],
                         "unbracketed_event_prefix")

    def test_positive_short_reference_does_not_claim_long_or_human(self):
        fixture = immutable_json("evaluation/fixtures/independent_adaptive_1s_synthetic.json")
        report = immutable_json("evaluation/results/human_noise_adaptive_reference_synthetic.json")
        self.assertEqual(fixture["origin"], "synthetic")
        self.assertEqual(fixture["horizon_ms"], 1000)
        self.assertEqual(fixture["samples"], 50000)
        self.assertEqual(report["status"], "short_synthetic_reference_pass_not_full_qualification")
        self.assertEqual(report["fixture"]["sha256"],
                         FILES["evaluation/fixtures/independent_adaptive_1s_synthetic.json"][1])
        self.assertTrue(report["fixture"]["independently_sealed_before_solver_implementation"])
        self.assertFalse(report["real_source_access"] or report["full_19s_qualification"]
                         or report["biological_qualification"] or report["model_promotion"])
        actual = report["actual"]
        result = actual["result"]
        self.assertTrue(actual["one_shot"] and actual["synthetic_only"])
        self.assertFalse(actual["rigorous_crossing_proof"] or actual["full_19s_qualification"])
        self.assertEqual(result["candidate_events"], 19)
        self.assertEqual(result["finer_events"], 19)
        self.assertTrue(result["numerically_eligible"] and result["short_synthetic_only"])
        self.assertFalse(result["biological_pass"] or result["full_19s_qualification"])
        self.assertLessEqual(result["max_ordered_event_displacement_ms"], .5)
        self.assertLessEqual(result["full_common_voltage_rmse_mV"], .5)
        self.assertLessEqual(actual["elapsed_seconds"], report["solver"]["budget_seconds"])
        self.assertLessEqual(actual["total_rhs_calls"], report["solver"]["budget_rhs_calls"])
        self.assertEqual(actual["total_rhs_calls"],
                         result["candidate_rhs_calls"] + result["finer_rhs_calls"])


if __name__ == "__main__":
    unittest.main()
