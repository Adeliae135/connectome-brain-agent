"""Guard the sanitized TRAIN-only aggregate; never access raw response data."""
from pathlib import Path
import hashlib
import json
import unittest

ARCHIVE = (Path(__file__).resolve().parents[1] /
    "data/empirical/human_patchseq/archive/human_l2_exploratory_passive_calibration")
AGGREGATE_SHA256 = "b4108063da47b2c20b598a7d7cc29312a64b2ba22dafbb9fbabe3f58bc4d0cc1"


class HumanL2ExploratoryPassiveArchive(unittest.TestCase):
    def setUp(self):
        self.data = (ARCHIVE / "aggregate.json").read_bytes()
        self.summary = json.loads(self.data)

    def test_exact_sanitized_summary_and_scope(self):
        self.assertEqual(hashlib.sha256(self.data).hexdigest(), AGGREGATE_SHA256)
        self.assertEqual((ARCHIVE / ".gitattributes").read_text().splitlines(),
                         ["aggregate.json -text"])
        self.assertEqual(set(self.summary), {
            "schema", "scope", "source_contract", "partition",
            "ordinal_results", "claims"})
        self.assertEqual(self.summary["schema"], "adult_human_l2_exploratory_passive_train_summary_v1")
        self.assertEqual({p.name for p in ARCHIVE.iterdir() if p.is_file()},
                         {"aggregate.json", ".gitattributes"})

    def test_partition_and_locked_response_values(self):
        p = self.summary["partition"]
        rows = self.summary["ordinal_results"]
        self.assertEqual([r["ordinal"] for r in rows], [1, 2])
        self.assertEqual(p["adult_human_L2_cells"], len(rows))
        self.assertEqual([r["negative_train_sweeps_QC_passed"] for r in rows], [3, 2])
        self.assertEqual([r["negative_train_sweeps_QC_evaluated"] for r in rows], [3, 2])
        self.assertEqual(sum(r["negative_train_sweeps_QC_passed"] for r in rows),
                         p["negative_train_sweeps_qc_passed"])
        self.assertEqual(sum(r["negative_train_sweeps_QC_evaluated"] for r in rows),
                         p["negative_train_sweeps_qc_evaluated"])
        self.assertEqual((p["negative_train_sweeps_qc_passed"], p["negative_train_sweeps_qc_evaluated"]), (5, 5))
        self.assertEqual(p["negative_train_value_count"], 2005000)
        self.assertEqual([r["negative_heldout_sweeps_locked"] for r in rows], [1, 1])
        self.assertEqual(sum(r["negative_heldout_sweeps_locked"] for r in rows),
                         p["negative_heldout_sweeps_locked"])
        self.assertEqual(p["negative_heldout_sweeps_locked"], 2)
        self.assertEqual(p["negative_heldout_sweeps_read"], 0)
        self.assertEqual([r["negative_heldout_sweeps_read"] for r in rows], [0, 0])
        self.assertEqual(p["noise_response_values_read"], 0)
        self.assertEqual(p["heldout_response_values_read"], 0)
        self.assertIs(p["heldout_response_QC_evaluated"], False)

    def test_reported_passive_training_metrics_and_lolo_abstention(self):
        rows = self.summary["ordinal_results"]
        self.assertEqual([(r["initial_default_passive_level_balanced_RMSE_mV"],
                           r["fitted_passive_level_balanced_RMSE_mV"],
                           r["reported_condition_number"]) for r in rows],
                         [(7.734945, 1.154043, 10.9981),
                          (9.072501, 0.222461, 38.96247)])
        for row in rows:
            self.assertLess(row["fitted_passive_level_balanced_RMSE_mV"],
                            row["initial_default_passive_level_balanced_RMSE_mV"])
        self.assertEqual(rows[0]["TRAIN_only_LOLO"], {
            "evaluable": True, "evaluated": 3, "passed": 3,
            "status": "TRAIN_only_pass"})
        self.assertEqual(rows[1]["TRAIN_only_LOLO"], {
            "evaluable": False, "evaluated": 0, "passed": None,
            "status": "not_evaluable", "TRAIN_levels_remaining_after_leave_out": 1})

    def test_source_specific_legacy_contract_and_separate_qc(self):
        contract = self.summary["source_contract"]
        self.assertEqual(contract["source_family"], "Allen adult human L2")
        self.assertEqual((contract["legacy_AI_pipeline_version"], contract["legacy_NWB_version"]), ("1.0", "1.0.5"))
        self.assertEqual(contract["units"], "SI")
        self.assertIs(contract["offset_field_present"], False)
        self.assertIs(contract["stored_values_already_SI"], True)
        self.assertIs(contract["offset_absence_valid_for_legacy_schema"], True)
        self.assertIs(contract["embedded_conversion_reapplied"], False)
        self.assertIs(contract["numeric_offset_invented"], False)
        self.assertIs(contract["generic_decoder_changed"], False)
        self.assertIs(contract["source_specific_normalization_only"], True)
        self.assertIs(contract["generic_NWB_unit_or_offset_rule_changed"], False)
        self.assertEqual(contract["metadata_and_command_QC"], {"passed": 89, "recorded_checks": 89})
        self.assertIs(contract["independent_source_exclusion_complete"], False)

    def test_no_biological_gate_or_model_promotion(self):
        claims = self.summary["claims"]
        self.assertIs(claims["active_response_followup_pending"], False)
        self.assertIs(claims["active_response_followup_reported_separately"], True)
        for flag in ("original_strict_repeat_gate_passed", "heldout_validation_completed",
                     "active_firing_qualification", "biological_qualification",
                     "candidate_selected", "model_promotion", "full_population_claim",
                     "parameter_identifiability_established", "default_changed",
                     "live_runtime_changed", "acceptance_gates_relaxed"):
            self.assertIs(claims[flag], False)


if __name__ == "__main__":
    unittest.main()
