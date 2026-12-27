"""Validate the immutable free-T4 long screen offline, without a CUDA or PyTorch import."""

import hashlib
import json
from pathlib import Path
import statistics
import unittest

from evaluation.native_cuda_budget_long_plan import condition_spec, validate_report


RESULTS = Path(__file__).resolve().parents[1] / "evaluation" / "results"
STEM = "native_cuda_budget_identity_long_t4"
RAW_SHA = "40c3699149d9a1125ee0d63c53669a53f0774e71e914252f38508a5c262916f6"
RECEIPT_SHA = "36ef8916c004b4822f465aa045da8b626b6e8d73b314a8db8fc9ecd93fa9e739"


def artifact(suffix):
    return (RESULTS / f"{STEM}_{suffix}.json").read_bytes()


class TestLongT4Evidence(unittest.TestCase):
    def test_immutable_raw_and_published_source(self):
        raw, receipt = artifact("qc"), artifact("provenance")
        self.assertEqual((len(raw), hashlib.sha256(raw).hexdigest()), (4086, RAW_SHA))
        self.assertEqual((len(receipt), hashlib.sha256(receipt).hexdigest()), (1474, RECEIPT_SHA))
        m = json.loads(receipt)
        self.assertEqual(m["commit"], "82ece5473929d02eee1e6ec0b980a4bca775741b")
        self.assertEqual(m["tree"], "8d3b54c12c5153162a07306403cab87912d529fe")
        self.assertEqual(m["device"], "Tesla T4")
        self.assertEqual(m["status"], "finished")
        self.assertEqual(m["verified_git_blobs"]["evaluation/native_cuda_budget_long_plan.py"],
                         "7d4758793108f40f1a9bb249226fd6bc7ce4301a")
        self.assertEqual(m["verified_git_blobs"]["evaluation/native_cuda_learning_chunk.py"],
                         json.loads(raw)["wrapper_blob"])
        self.assertEqual([(c["name"], c["exit"]) for c in m["commands"]],
                         [("long-plan", 0), ("identity-cuda", 0),
                          ("bounded-run", 0), ("report-gates", 0)])

    def test_complete_admission_reference_and_native_restores(self):
        r = json.loads(artifact("qc"))
        self.assertTrue(validate_report(r))  # Original qualification logic; CPU only.
        self.assertEqual(r["condition"], condition_spec(65536, 1024))
        self.assertEqual(r["environment"]["cuda_device_name"], "Tesla T4")
        self.assertIs(r["profile_requested"], False)
        self.assertNotIn("budget_profile", r)
        p, v = r["preflight"], r["validation"]
        self.assertEqual(p["host_required_bytes"], 5876219904)
        self.assertEqual(p["cuda_required_bytes"], 5540675584)
        self.assertEqual(p["original_plan"]["native_state_limit"], 10000000)
        self.assertEqual(v["compared_spike_positions"], 67108864)
        self.assertEqual(v["compared_analog_positions"], 268435456)
        self.assertEqual((v["spikes"], v["spike_mismatches"], v["changed_batch_edges"]),
                         (7471104, 0, 839325))
        self.assertEqual((v["native_chunks"], v["reference_tiles"]), (2, 16))
        for key in ("base_restore", "identity_restore", "independent_reference",
                    "native_signed_outputs_and_checkpoint", "candidate_reference_via_exact_native"):
            self.assertEqual(v[key], "passed", key)
        for side in ("base", "identity"):
            self.assertEqual((r["threshold"][side]["spikes"], r["threshold"][side]["spike_mismatches"]),
                             (29126, 0))

    def test_instrument_free_paired_gain_is_not_median_throughput_gain(self):
        r = json.loads(artifact("qc"))
        base, identity = (r["samples_seconds"][side] for side in ("base", "identity"))
        ratios = [a / b for a, b in zip(base, identity, strict=True)]
        self.assertEqual(len(ratios), 5)
        self.assertEqual(ratios, r["paired_ratios"])
        paired_gain = statistics.median(ratios) - 1
        self.assertEqual(sum(x > 1 for x in ratios), 5)
        self.assertEqual(sum(x >= 1.05 for x in ratios), 3)
        self.assertGreaterEqual(paired_gain, 0.05)
        self.assertAlmostEqual(paired_gain, 0.05020867441187, places=12)
        self.assertAlmostEqual(1024 / statistics.median(base), r["steps_s"]["base"], places=9)
        self.assertAlmostEqual(1024 / statistics.median(identity), r["steps_s"]["identity"], places=9)
        throughput_gain = r["steps_s"]["identity"] / r["steps_s"]["base"] - 1
        self.assertAlmostEqual(throughput_gain, 0.052082988934672, places=12)
        self.assertIs(r["screen_qualified"], True)


if __name__ == "__main__":
    unittest.main()
