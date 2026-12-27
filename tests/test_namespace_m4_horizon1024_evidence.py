"""Offline checks of the archived measurements; no accelerator or runtime required."""
import hashlib
import json
import math
import statistics
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "evaluation/results/native_metal_gpu_horizon1024_namespace_m4.json"
MANIFEST = ROOT / "evaluation/results/native_metal_gpu_horizon1024_namespace_m4.manifest.json"
SHA = "4ad27e45f8cf26905f5c495eb8678e7a4a92e791025c69602aee3f7fb0ec8bcf"
COMMIT = "82ece5473929d02eee1e6ec0b980a4bca775741b"
TREE = "8d3b54c12c5153162a07306403cab87912d529fe"


class NamespaceM4HorizonEvidenceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.raw_bytes = RAW.read_bytes()
        cls.r = json.loads(cls.raw_bytes)
        cls.m = json.loads(MANIFEST.read_bytes())

    def test_integrity_and_pinned_source(self):
        self.assertEqual(len(self.raw_bytes), 6054)
        self.assertEqual(hashlib.sha256(self.raw_bytes).hexdigest(), SHA)
        self.assertEqual(self.m["report"]["sha256"], SHA)
        self.assertEqual(self.m["source"]["commit"], self.r["environment"]["github_sha"])
        self.assertEqual((self.m["source"]["commit"], self.m["source"]["tree"]), (COMMIT, TREE))
        self.assertTrue(self.m["source"]["pre_run_clean_status"])
        native = self.m["source"]["git_blob_ids"]["evaluation/native_metal_learning_chunk.py"]
        self.assertEqual(native, "13334e7425f590549846c9d47a72f3869233382d")
        self.assertFalse(self.m["validation"]["defaults_modified"])

    def test_fixed_conditions_and_correctness(self):
        self.assertEqual(self.r["status"], "complete")
        self.assertEqual(self.r["condition"], {"neurons": 65536, "edges": 1048576,
                         "steps": 1024, "chunks": {"short": 256, "long": 512},
                         "reference_tile": 64, "learning": "competitive"})
        self.assertTrue(self.r["environment"]["mps_available"])
        self.assertEqual(self.r["environment"]["device"], "mps")
        self.assertTrue(self.r["preflight"]["allowed"])
        self.assertEqual(self.r["preflight"]["required_bytes"], 3288334336)
        self.assertEqual(self.r["preflight"]["native_state_limit"], 10000000)
        self.assertEqual(self.r["native_exact_checkpoint"], "passed")
        for arm, chunks in (("short", 4), ("long", 2)):
            p = self.r["parity"][arm]
            self.assertEqual((p["native_chunks"], p["reference_tiles"]), (chunks, 16))
            self.assertEqual(p["spike_mismatches"], 0)
            self.assertEqual(p["compared_spike_positions"], 65536 * 1024)
            self.assertEqual(p["compared_analog_positions"], 4 * 65536 * 1024)
            self.assertEqual((p["spikes"], p["changed_batch_edges"]), (7471104, 839325))
            self.assertEqual(p["checkpoint_restore_continuation"], "passed")
            self.assertEqual(p["full_checkpoint_parity"], "passed")
            self.assertEqual(self.r["input_exact"][arm]["reward_positions"], 1024)
            self.assertEqual(self.r["input_exact"][arm]["negative"], 64)
            self.assertEqual(self.r["input_exact"][arm]["positive"], 64)

    def test_ratios_from_raw_wall_times(self):
        self.assertEqual(self.r["sample_orders"], [["short", "long"], ["long", "short"]] * 2
                         + [["short", "long"]])
        def times(arm):
            t = self.r["timing"][arm]
            s = t["samples_seconds"]
            self.assertEqual(len(s), 5)
            self.assertTrue(all(math.isfinite(x) and x > 0 for x in s))
            self.assertAlmostEqual(statistics.median(s), t["median_seconds"])
            throughput = 1024 / statistics.median(s)
            self.assertAlmostEqual(throughput, t["steps_s"])
            self.assertAlmostEqual(throughput, self.m["observed"][arm + "_median_steps_s"])
            return s
        short, long = times("short"), times("long")
        ratios = [s / l for s, l in zip(short, long)]
        self.assertEqual(ratios, self.r["paired"]["ratios"])
        self.assertAlmostEqual(statistics.median(ratios), self.m["observed"]["median_paired_ratio"])
        self.assertAlmostEqual(statistics.median(short) / statistics.median(long),
                               self.m["observed"]["median_throughput_ratio"])
        self.assertEqual(sum(x > 1 for x in ratios), self.m["observed"]["long_faster_pairs"])

    def test_artifact_is_evidence_not_promotion(self):
        self.assertIsNone(self.r["environment"]["github_run_id"])
        self.assertTrue(self.m["validation"]["unchanged_gates"])
        self.assertTrue(self.m["cleanup_receipt"]["deleted_after_verified_raw_export"])
        self.assertEqual(self.m["cleanup_receipt"]["remaining_owned_devboxes"], 0)
        self.assertEqual(self.m["hardware_receipt"]["metal_device"], "Apple Paravirtual device")


if __name__ == "__main__":
    unittest.main()
