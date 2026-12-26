"""Offline verification of immutable actual negative performance screen."""
import hashlib
import json
import statistics
import unittest
from pathlib import Path


REPORT = Path(__file__).resolve().parents[1] / "evaluation/results/native_cuda_four_delay_t4_qc.json"
DIGEST = "a10d4d03ab534cf89cc51c0ef61ea32c76331a945493890e84e76c755099e681"


class TestFourDelayActualReport(unittest.TestCase):
    def test_actual_exact_evidence(self):
        raw = REPORT.read_bytes()
        self.assertEqual(len(raw), 4139)
        self.assertEqual(hashlib.sha256(raw).hexdigest(), DIGEST)
        d = json.loads(raw)
        self.assertEqual(d["status"], "complete")
        self.assertEqual(d["condition"], dict(neurons=65536, edges=1048576,
                                             steps=256, chunk=128,
                                             learning="competitive", dtype="float32"))
        self.assertEqual(d["environment"]["cuda_device_name"], "Tesla T4")
        self.assertTrue(d["preflight"]["allowed"])
        self.assertEqual(d["exact_native"], dict(spike_positions=16777216,
                                                analog_positions=67108864,
                                                signed_checkpoint="passed",
                                                restored_continuation="passed"))
        for variant in ("base", "four_delay"):
            a = d["independent_parity"][variant]
            self.assertEqual(a["spike_mismatches"], 0)
            self.assertEqual(a["spikes"], 1878699)
            self.assertEqual(a["changed_batch_edges"], 839325)
            self.assertEqual(a["full_checkpoint_parity"], "passed")
            self.assertEqual(a["checkpoint_restore_continuation"], "passed")
            self.assertEqual(d["threshold"][variant]["spike_mismatches"], 0)
            self.assertEqual(d["threshold"][variant]["spikes"], 29126)
            self.assertEqual(d["native_calls"][variant], dict(steps=1280, chunks=10,
                                                            last_dispatches=528, host_calls=1))

    def test_failed_speedup_gate(self):
        d = json.loads(REPORT.read_bytes())
        base, new = (d["samples_seconds"][k] for k in ("base", "four_delay"))
        self.assertEqual(len(base), 5)
        self.assertEqual(len(new), 5)
        paired = [a / b for a, b in zip(base, new, strict=True)]
        self.assertEqual(paired, d["paired_ratios"])
        self.assertEqual(sum(x > 1 for x in paired), 4)
        self.assertLess(statistics.median(paired), 1.05)
        self.assertFalse(d["screen_qualified"])
        for name, samples in (("base", base), ("four_delay", new)):
            self.assertEqual(d["steps_s"][name], 256 / statistics.median(samples))


if __name__ == "__main__":
    unittest.main()
