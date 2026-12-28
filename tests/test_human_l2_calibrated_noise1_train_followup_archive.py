"""Verify the sanitized historical active TRAIN summary, never source responses."""
from pathlib import Path
import hashlib
import json
import unittest

ROOT = Path(__file__).resolve().parents[1]
ARCHIVE = ROOT / "data/empirical/human_patchseq/archive/human_l2_calibrated_noise1_train_followup"
PASSIVE = ROOT / "data/empirical/human_patchseq/archive/human_l2_exploratory_passive_calibration"
AGGREGATE_SHA256 = "103da44fef4f38579e174f62f73bf7bf1914090a4acabfdd7b0c3f3031c6797f"
PASSIVE_SHA256 = "b4108063da47b2c20b598a7d7cc29312a64b2ba22dafbb9fbabe3f58bc4d0cc1"


class HumanL2CalibratedNoise1TrainArchive(unittest.TestCase):
    def setUp(self):
        self.data = (ARCHIVE / "aggregate.json").read_bytes()
        self.summary = json.loads(self.data)

    def test_exact_sanitized_active_summary_and_passive_link(self):
        self.assertEqual(hashlib.sha256(self.data).hexdigest(), AGGREGATE_SHA256)
        self.assertEqual((ARCHIVE / ".gitattributes").read_text().splitlines(), ["aggregate.json -text"])
        self.assertEqual({p.name for p in ARCHIVE.iterdir() if p.is_file()},
                         {"aggregate.json", ".gitattributes"})
        self.assertEqual(self.summary["schema"], "adult_human_l2_calibrated_noise1_train_diagnostic_v1")
        self.assertEqual(set(self.summary), {"schema", "scope", "passive_reference",
                         "partition_and_protocol", "transfer_and_eligibility", "ordinal_results", "claims"})
        self.assertEqual(self.summary["passive_reference"], "HUMAN_L2_EXPLORATORY_PASSIVE_CALIBRATION.md")
        passive_bytes = (PASSIVE / "aggregate.json").read_bytes()
        self.assertEqual(hashlib.sha256(passive_bytes).hexdigest(), PASSIVE_SHA256)
        passive = json.loads(passive_bytes)
        self.assertFalse(passive["claims"]["active_response_followup_pending"])
        self.assertTrue(passive["claims"]["active_response_followup_reported_separately"])
        self.assertEqual(passive["source_contract"]["metadata_and_command_QC"], {"passed": 89, "recorded_checks": 89})
        self.assertEqual(passive["partition"]["negative_train_sweeps_qc_passed"],5)
        self.assertEqual(passive["partition"]["negative_train_sweeps_qc_evaluated"],5)
        self.assertEqual(passive["partition"]["negative_heldout_sweeps_locked"],2)
        self.assertEqual(passive["partition"]["negative_heldout_sweeps_read"],0)
        self.assertFalse(passive["claims"]["original_strict_repeat_gate_passed"])

    def test_train_only_candidate_and_repeat_denominators(self):
        p = self.summary["partition_and_protocol"]
        self.assertEqual(p["adult_human_L2_cells"], 2)
        self.assertEqual(p["each_cell_candidates_evaluated_once"], 37)
        self.assertEqual(p["total_candidates_evaluated_once_per_cell_sum"], 74)
        self.assertEqual(p["adult_human_L2_cells"] * p["each_cell_candidates_evaluated_once"],
                         p["total_candidates_evaluated_once_per_cell_sum"])
        self.assertEqual(p["each_cell_exact_TRAIN_repeats"],4)
        self.assertEqual(p["distinct_TRAIN_repeats_across_cells"],8)
        self.assertEqual(p["adult_human_L2_cells"] * p["each_cell_exact_TRAIN_repeats"],
                         p["distinct_TRAIN_repeats_across_cells"])
        self.assertEqual(p["repeat_visits"],16)
        self.assertEqual(p["previously_exposed_TRAIN_sample_count"],21816000)
        for field in ("Noise2_response_values_read", "negative_heldout_response_values_read",
                      "negative_response_values_read_in_active_stage"):
            self.assertEqual(p[field],0)
        self.assertFalse(p["independent_fresh_evidence"])
        self.assertEqual(self.summary["transfer_and_eligibility"],{
            "transfer_TRAIN_repeats_passed":8, "transfer_TRAIN_repeats_evaluated":8,
            "hard_event_eligible_nonbound_candidates":0, "total_candidates_evaluated":74,
            "transfer_pass_is_hard_event_gate_pass":False})

    def test_ordinal_one_exact_baseline_and_undefined_conditional(self):
        a = self.summary["ordinal_results"][0]
        self.assertEqual(a["ordinal"],1)
        self.assertEqual(a["comparison_baseline"],"fixed_default")
        self.assertEqual(a["comparison_target"],"diagnostic_selected")
        self.assertTrue(a["prior_fixed_trained_winner_bound_touched"])
        self.assertFalse(a["prior_fixed_trained_winner_comparison_reported"])
        self.assertEqual(a["count_MAE"],{"baseline":15.0,"selected":1.5})
        self.assertEqual(a["observed_firing_epochs"],8)
        self.assertEqual(a["missed_firing_epochs"],{"baseline":8,"selected":0})
        self.assertEqual(a["firing_only_F1"],{"baseline":0.0,"selected":0.219557})
        self.assertEqual(a["censored_first_event_MAE_ms"],{"baseline":100.0,"selected":55.1875,"censor_cap_ms":100})
        self.assertEqual(a["conditional_first_event_MAE_ms"],{
            "baseline":None,"selected":93.8575,"selected_event_containing_epochs":8,
            "observed_event_containing_epochs":8,"undefined_baseline_reason":"no observed firing epoch predicted"})
        self.assertEqual(a["voltage_RMSE_mV"],{"baseline":8.541582,"selected":13.202292})
        self.assertEqual(a["strict_passing_epochs"],{"baseline":1,"selected":0,"evaluated":12})
        self.assertFalse(a["selected_joint_gate_passed"])
        self.assertTrue(a["count_gain_vs_calibrated_baseline_reported"])

    def test_ordinal_two_exact_baseline_and_event_denominators(self):
        a = self.summary["ordinal_results"][1]
        self.assertEqual(a["ordinal"],2)
        self.assertEqual(a["comparison_baseline"],"previous_fixed_trained_winner")
        self.assertEqual(a["comparison_target"],"calibrated_selected")
        self.assertEqual(a["count_MAE"],{"baseline":7.166667,"selected":4.166667})
        self.assertEqual(a["observed_firing_epochs"],8)
        self.assertEqual(a["missed_firing_epochs"],{"baseline":0,"selected":0})
        self.assertEqual(a["false_firing_epochs"],{"baseline":0,"selected":0})
        self.assertEqual(a["firing_only_F1"],{"baseline":0.218379,"selected":0.356299})
        self.assertEqual(a["censored_first_event_MAE_ms"],{"baseline":22.8725,"selected":31.2225,"censor_cap_ms":100})
        self.assertEqual(a["conditional_first_event_MAE_ms"],{
            "baseline":22.8725,"selected":31.2225,"baseline_event_containing_epochs":8,
            "selected_event_containing_epochs":8,"observed_event_containing_epochs":8})
        for comparison in ("baseline","selected"):
            self.assertEqual(a["conditional_first_event_MAE_ms"][comparison],
                             a["censored_first_event_MAE_ms"][comparison])
        self.assertEqual(a["voltage_RMSE_mV"],{"baseline":8.069999,"selected":11.209861})
        self.assertEqual(a["strict_passing_epochs"],{"baseline":0,"selected":4,"evaluated":12})
        self.assertFalse(a["selected_joint_gate_passed"])
        self.assertTrue(a["count_gain_vs_calibrated_baseline_reported"])

    def test_negative_qualification_not_overridden_by_training_gain(self):
        claims=self.summary["claims"]
        rows=self.summary["ordinal_results"]
        self.assertEqual([r["ordinal"] for r in rows],[1,2])
        for row in rows:
            self.assertLess(row["count_MAE"]["selected"],row["count_MAE"]["baseline"])
            self.assertGreater(row["voltage_RMSE_mV"]["selected"],row["voltage_RMSE_mV"]["baseline"])
            self.assertFalse(row["selected_joint_gate_passed"])
            self.assertTrue(row["count_gain_vs_calibrated_baseline_reported"])
        self.assertTrue(claims["TRAIN_only_exploratory"])
        for flag in ("original_strict_repeat_gate_relaxed","heldout_validation_completed",
                     "primary_qualification","native_qualification","hard_event_qualification",
                     "biological_qualification","population_generalization","production_candidate_selected",
                     "model_promotion","default_changed","live_runtime_changed","independent_source_exclusion_complete"):
            self.assertIs(claims[flag],False)


if __name__ == "__main__":
    unittest.main()
