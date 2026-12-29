"""Immutable actual CPU delay cache receipt guard, no engine imports."""
import hashlib
import json
from pathlib import Path
import statistics
import unittest

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "evaluation" / "results"
RAW = "prepared_delay_max_cache_screen_52530800049.json"
META = "prepared_delay_max_cache_screen_52530800049_provenance.json"
RAW_SHA = "1f4e86306fd24740961baf710522575651b918e8a4a7ebadb6927249ca0da8d0"
META_SHA = "6c973c2ac62e28f41115c3be216e6b46ea53f507d08d5f1537e8cb57c4fa5693"

class TestActualDelayCacheScreen(unittest.TestCase):
    def setUp(self):
        raw, provenance = (RESULTS / RAW).read_bytes(), (RESULTS / META).read_bytes()
        self.assertEqual(len(raw), 38717)
        self.assertEqual(hashlib.sha256(raw).hexdigest(), RAW_SHA)
        self.assertEqual(hashlib.sha256(provenance).hexdigest(), META_SHA)
        self.raw, self.meta = json.loads(raw), json.loads(provenance)

    def test_provenance_and_scope(self):
        self.assertEqual(self.meta["receipt_sha256"], RAW_SHA)
        self.assertEqual(self.meta["run_id"], 52530800049)
        self.assertEqual(self.meta["job_id"], 162523471998)
        self.assertEqual(self.meta["run_attempt"], 1)
        self.assertEqual(self.meta["event"], "workflow_dispatch")
        self.assertEqual(self.meta["workflow_blob"], "b29b2d5406203a2dd6f34a9c2553ecbf24efa419")
        self.assertEqual(self.meta["checkout_sha"], "be1a62c3fc76284b36f5cfeaffb6736bb52a5a44")
        self.assertEqual(self.raw["source_base_commit"], self.meta["source_base_commit"])
        self.assertEqual(self.raw["source_base_tree"], self.meta["source_base_tree"])
        self.assertEqual(self.meta["independent_pure_validator"], "VALIDATED_DELAY_MAX_CACHE_SCREEN_V1")
        self.assertIs(self.meta["independent_validator_loaded_engine"], False)
        self.assertEqual(self.raw["status"], "completed")
        self.assertEqual(self.raw["runtime"]["device"], "cpu")
        self.assertIsNone(self.raw["runtime"]["cuda_build"])
        self.assertIsNone(self.raw["runtime"]["hip_build"])
        self.assertEqual(self.raw["configuration"]["all_simulated_outer_steps"], 1504)
        self.assertEqual([(r["neurons"], r["edges"], r["stimulus_profile"]) for r in self.raw["rows"]],
                         [(128, 2048, "stress"), (128, 2048, "sparse"), (1024, 16384, "stress"), (1024, 16384, "sparse")])
        attrs = (ROOT / ".gitattributes").read_text(encoding="utf-8").splitlines()
        for name in (RAW, META):
            self.assertEqual(attrs.count(f"evaluation/results/{name} -text"), 1)

    def test_numerical_storage_and_scan_evidence(self):
        spikes = analog = 0
        for row in self.raw["rows"]:
            self.assertEqual(row["arms"], {"baseline": "PreparedLearningCircuit", "candidate": "DelayMaxCacheLearningCPU"})
            self.assertIs(row["exact_original_engine_and_binding_checks"], True)
            for field in ("full_same_mode_trace_and_checkpoint_exact",
                          "full_independent_reference_existing_tolerances",
                          "split_checkpoint_exact", "cross_restore_exact", "inhibitory_weights_unchanged"):
                self.assertIs(row["parity"][field], True)
            spikes += row["parity"]["spike_comparisons_same_mode"]
            analog += row["parity"]["analog_comparisons_same_mode"]
            self.assertEqual(row["storage"]["baseline"], row["storage"]["candidate"])
            self.assertEqual(row["storage"]["actual_removed_unique_backing_bytes"], 0)
            self.assertIs(row["storage"]["allocator_rss_peak_or_traffic_measured"], False)
            old, new = (row["delay_diagnostic"][a] for a in ("baseline", "candidate"))
            self.assertEqual(old["observed_configuration_tuple_scans_per_chunk"], [6, 6])
            self.assertEqual(new["observed_configuration_tuple_scans_per_chunk"], [0, 0])
            self.assertEqual(new["observed_candidate_cache_hits_per_chunk"], [6, 6])
            self.assertEqual(old["source_level_logical_tuple_entries_visited"], 12 * row["edges"])
            self.assertEqual(new["source_level_logical_tuple_entries_visited"], 0)
            self.assertEqual(old["final_checkpoint_sha256"], new["final_checkpoint_sha256"])
            self.assertEqual(new["final_checkpoint_sha256"], row["parity"]["final_checkpoint_sha256"])
        self.assertEqual((spikes, analog), (36864, 147456))

    def test_all_paired_durations(self):
        pairs = wins = 0
        for row in self.raw["rows"]:
            timing = row["timing"]
            baseline, candidate = (timing[a]["samples_ns"] for a in ("baseline", "candidate"))
            self.assertEqual(len(baseline), 6)
            self.assertEqual(len(candidate), 6)
            self.assertEqual(len(row["measured_pair_order"]), 6)
            self.assertTrue(all(type(n) is int and n > 0 for n in baseline + candidate))
            ratios = [a/b for a,b in zip(baseline, candidate)]
            for actual, expected in zip(timing["paired_baseline_over_candidate"], ratios):
                self.assertAlmostEqual(actual, expected, places=12)
            self.assertAlmostEqual(timing["paired_median_ratio"], statistics.median(ratios), places=12)
            self.assertEqual(timing["candidate_wins"], sum(a>b for a,b in zip(baseline,candidate)))
            for key, samples in (("baseline",baseline),("candidate",candidate)):
                self.assertAlmostEqual(timing[key]["median_steps_per_second"], 16e9/statistics.median(samples), places=9)
            pairs += len(baseline)
            wins += timing["candidate_wins"]
        self.assertEqual((pairs,wins), (24,24))
