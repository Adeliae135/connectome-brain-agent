"""Guard archived aggregate receipts, not today's model, parameters or raw data."""
import hashlib
import json
import unittest
from pathlib import Path


ARCHIVE = Path(__file__).resolve().parents[1] / "data/empirical/human_patchseq"
RECEIPTS = {
    "l3": ("older_l3_supra_250_500_exploratory_qc.json",
           "9e099abb9b308f3df86df910156fb0fab1a65bb02dadae3943d15aa84679f41a"),
    "plan": ("supra_joint_training_synthetic_qc.json",
             "1947f1e41bbdd890cfd305ecc633707d31c31f12f62da543ab2e4050d04f9029"),
    "l4": ("l4_supra_joint_training_abstention_qc.json",
           "65be80612eb9530af7b5ad23f4fd69b6d194c1e0c082a14c0fbb7e77aa6209e9"),
}


class HighRangeArchiveTests(unittest.TestCase):
    def receipt(self, key):
        name, sha256 = RECEIPTS[key]
        data = (ARCHIVE / name).read_bytes()
        self.assertEqual(hashlib.sha256(data).hexdigest(), sha256, name)
        return json.loads(data)

    def test_historical_method_provenance(self):
        l3, plan, l4 = (self.receipt(key) for key in ("l3", "plan", "l4"))
        self.assertEqual(l3["method_pins"], l4["method_pins"])
        self.assertEqual(l3["repository_main"], l4["repository_main"])
        self.assertEqual(l3["repository_main"], "eef49a2eb11fdabca0266f55d222aef3043a6a24")
        pins = {Path(row["path"]).stem: row["sha"] for row in l3["method_pins"]}
        self.assertEqual(len(pins), 8)
        for name, sha in plan["source_code_pins"].items():
            self.assertEqual(pins[name], sha)
        self.assertEqual(l4["approved_synthetic_score_blob"],
                         "ed7271902c6e3d54f434cbc75fb9ee051af9a66c")
        # Pin only provenance recorded in receipts; never freeze live helper file hashes.

    def test_l3_count_gain_is_not_firing_time_validation(self):
        r = self.receipt("l3")
        self.assertEqual(r["schema"], "human-older-L3-supra-250-500-exploratory-v1")
        self.assertIs(r["unchanged_original_validation_gate"], True)
        self.assertIs(r["independent_human_validation"], False)
        self.assertIs(r["model_promotion"], False)
        actual = r["result"]
        self.assertIs(actual["original_holdout_read"], False)
        self.assertIs(actual["provider_manual_qc_confirmed"], False)
        self.assertIs(actual["separate_high_range_engineering_pass"], False)
        held = actual["holdout"]
        self.assertEqual((held["groups"], held["accepted"], held["observed_spiking"],
                          held["observed_silent"]), (4, 15, 14, 1))
        by_model = actual["heldout_aggregate"]
        self.assertEqual(tuple(by_model[k]["mean_count_error"] for k in
                               ("fitted", "default_adex", "frozen_passive_lif")), (0.5, 4, 8))
        fit = by_model["fitted"]
        self.assertEqual((fit["actual_count"], fit["predicted_count"], fit["matched_5ms"],
                          fit["missed"], fit["false_positive"], fit["micro_f1_5ms"]),
                         (22, 22, 0, 22, 22, 0))
        self.assertEqual((fit["both_fired_sweeps"], fit["passed_sweeps"],
                          fit["passed_spiking_sweeps"]), (9, 1, 0))
        self.assertAlmostEqual(fit["first_error_conditional_both_fired_mean_ms"], 21.04444444)
        self.assertGreater(fit["mean_subthreshold_rmse_mV"], 5.0)

    def test_prospective_plan_is_not_a_fit_and_matches_the_later_lock(self):
        plan, l4 = self.receipt("plan"), self.receipt("l4")
        self.assertEqual(plan["schema"], "human-supra-joint-training-synthetic-prospective-v1")
        for key in ("physiological_high_outcomes_read", "original_holdouts_read",
                    "model_fitted", "original_gate_changed"):
            self.assertIs(plan[key], False, key)
        tests = plan["synthetic_tests"]
        self.assertEqual((tests["discovered"], tests["passed"]), (7, 7))
        self.assertIs(tests["actual_fit"], False)
        self.assertEqual(plan["prospective_L4_stimulus_plan"], l4["actual"]["plan"])

    def test_l4_train_only_abstention_leaves_five_high_sweeps_unexamined(self):
        r = self.receipt("l4")
        self.assertEqual(r["schema"], "human-L4-supra-joint-training-actual-abstention-v1")
        self.assertIs(r["refinement_performed"], False)
        self.assertIs(r["high_holdout_opened"], False)
        self.assertIs(r["no_model_promotion"], True)
        actual = r["actual"]
        for key in ("high_holdout_read", "original_holdouts_read", "original_validation_gate_changed",
                    "real_source_relabeled_synthetic", "provider_manual_qc_confirmed",
                    "independent_validation", "model_promoted"):
            self.assertIs(actual[key], False, key)
        training = actual["training"]
        self.assertIs(training["holdout_read"], False)
        self.assertEqual((actual["passive_train"]["accepted"], training["lower"]["accepted"],
                          training["supra"]["groups"], training["supra"]["accepted"]),
                         (4, 15, 4, 8))
        plan = actual["plan"]
        self.assertEqual((plan["supra_holdout_levels"], plan["counts"]["supra_holdout"]), (1, 5))
        bank = actual["global_bank"]
        self.assertEqual((bank["candidate_count"], bank["finite_objective_count"],
                          bank["count_presence_coverage_guard_nonbound_count"],
                          bank["all_joint_training_checks_nonbound_count"],
                          bank["all_checks_and_gain_count"]), (257, 257, 0, 0, 0))
        self.assertIsNone(bank["best_count_guarded"])
        best = bank["best_unconstrained"]["metrics"]
        self.assertIs(best["training_only"], True)
        self.assertIs(best["all_joint_training_checks"], False)
        self.assertLess(best["group_balanced_objective"], actual["default_train"]["group_balanced_objective"])
        self.assertEqual(actual["status"], "abstained_no_count_presence_coverage_guarded_coarse")


if __name__ == "__main__":
    unittest.main()
