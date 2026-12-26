"""Verify immutable actual T4 budget screen and separate untimed counts."""
import hashlib
import json
import statistics
import unittest
from pathlib import Path


REPORT = Path(__file__).resolve().parents[1] / "evaluation/results/native_cuda_budget_identity_t4_qc.json"
DIGEST = "1a125c2b908ea50dae83c1cfec5b7a1e76cc64793ef5004d22f8007ce616b98b"


class TestBudgetIdentityActualReport(unittest.TestCase):
    def test_actual_exact_report(self):
        raw = REPORT.read_bytes()
        self.assertEqual(len(raw), 9733)
        self.assertEqual(hashlib.sha256(raw).hexdigest(), DIGEST)
        d = json.loads(raw)
        self.assertEqual(d["kind"], "native_cuda_budget_identity_v1")
        self.assertEqual(d["status"], "complete")
        self.assertEqual(d["condition"], dict(neurons=65536, edges=1048576,
                                              steps=256, chunk=128,
                                              learning="competitive", dtype="float32"))
        self.assertEqual(d["environment"]["cuda_device_name"], "Tesla T4")
        self.assertTrue(d["preflight"]["allowed"])
        self.assertEqual(d["exact_native"], dict(spike_positions=16777216,
                                analog_positions=67108864, signed_checkpoint="passed",
                                restored_continuation="passed"))
        for v in ("base", "identity"):
            a = d["independent_parity"][v]
            self.assertEqual(a["spike_mismatches"], 0)
            self.assertEqual(a["spikes"], 1878699)
            self.assertEqual(a["changed_batch_edges"], 839325)
            self.assertEqual(a["full_checkpoint_parity"], "passed")
            self.assertEqual(a["checkpoint_restore_continuation"], "passed")
            self.assertEqual(d["threshold"][v]["spike_mismatches"], 0)
            self.assertEqual(d["threshold"][v]["spikes"], 29126)
            self.assertEqual(d["native_calls"][v], dict(steps=1280, chunks=10,
                               last_dispatches=528, host_calls=1))

    def test_real_speed_and_untimed_identity_counts(self):
        d = json.loads(REPORT.read_bytes())
        base, new = (d["samples_seconds"][k] for k in ("base", "identity"))
        self.assertEqual(len(base), 5)
        self.assertEqual(len(new), 5)
        ratios = [a/b for a,b in zip(base,new,strict=True)]
        self.assertEqual(ratios, d["paired_ratios"])
        self.assertEqual(sum(x > 1 for x in ratios), 5)
        self.assertGreaterEqual(statistics.median(ratios), 1.05)
        self.assertTrue(d["screen_qualified"])
        for k, samples in (("base",base),("identity",new)):
            self.assertEqual(d["steps_s"][k], 256 / statistics.median(samples))
        self.assertTrue(d["profile_requested"])
        q = d["budget_profile"]
        self.assertEqual(q["chunk_steps"], 32)
        self.assertEqual(q["bitwise_full_output_and_checkpoint"], "passed")
        self.assertEqual(q["checkpoint_restore"], "passed")
        rows = q["rewarded_steps"]
        self.assertEqual([r["step"] for r in rows], list(range(5,256,8)))
        for r in rows:
            self.assertEqual(r["identity_targets"] + r["scaled_targets"], 65536)
            self.assertEqual(r["identity_edges"] + r["scaled_edges"], 1048576)
        targets = sum(r["identity_targets"] for r in rows)
        edges = sum(r["identity_edges"] for r in rows)
        self.assertEqual(targets, 1725736)
        self.assertEqual(edges, 26935111)
        self.assertEqual(q["identity_target_fraction"], targets / (32*65536))
        self.assertEqual(q["identity_edge_fraction"], edges / (32*1048576))


if __name__ == "__main__":
    unittest.main()
