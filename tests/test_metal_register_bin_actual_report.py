"""Pinned actual M4 evidence, not a new performance measurement."""
import hashlib
import json
import math
import statistics
import unittest
from pathlib import Path

RESULTS = Path(__file__).resolve().parents[1] / "evaluation" / "results"


class TestActualRegisterBinReport(unittest.TestCase):
    def test_exact_actual_manifest_and_report(self):
        def load(name, size, digest):
            raw = (RESULTS / name).read_bytes()
            self.assertEqual(len(raw), size)
            self.assertEqual(hashlib.sha256(raw).hexdigest(), digest)
            return json.loads(raw)

        m = load("native_metal_register_bin_m4pro_manifest.json", 358,
                 "00bb5fc3f485740ce73a28dd0ac11843d1a2e4e7deda14b057d0156ddf3428a3")
        r = load("native_metal_register_bin_m4pro_qc.json", 6296,
                 "5d1d0839181c9d8a461a517822c7a83f8bc25e3ea06650336cf9c986fb270cdd")
        self.assertEqual(m["source_head"], "08399456fde7a5ba491f82d906c557573d1e6b05")
        self.assertEqual(m["source_tree"], "5c28e4f87a0b53e52e270de156b1b4ad51825e9a")
        self.assertEqual(m["circle_workflow"], "22856754-13a0-49b1-adad-9f173b592243")
        self.assertEqual(m["circle_build_num"], "21")
        self.assertEqual(m["cpu"], "Apple M4 Pro (Virtual)")
        self.assertEqual(m["memsize"], 28 * 1024**3)
        self.assertEqual(m["logical_cpu_count"], 6)
        self.assertEqual(r["status"], "complete")
        self.assertEqual(r["condition"], {"neurons":262144,"edges":2097152,
            "edges_per_neuron":8,"steps":256,"chunk":128,"reference_tile":64,
            "learning":"competitive"})
        self.assertTrue(r["environment"]["mps_available"])
        self.assertEqual(r["environment"]["device_type"], "mps")
        self.assertTrue(r["preflight"]["allowed"])
        self.assertGreaterEqual(min(r["preflight"]["host_available_bytes"],
            r["preflight"]["mps_recommended_bytes"]-r["preflight"]["mps_driver_allocated_bytes"]),
            r["preflight"]["required_bytes"])
        self.assertEqual(r["native_exact_checkpoint"], "passed")
        for k in ("base","bins"):
            native = r["exact_native"][k]
            self.assertEqual(native["full_outputs"], "passed")
            self.assertEqual(native["checkpoint"], "passed")
            self.assertEqual(native["spike_positions"], 262144*256)
            self.assertEqual(native["analog_positions"], 4*262144*256)
            parity = r["independent_parity"][k]
            self.assertEqual(parity["spike_mismatches"], 0)
            self.assertEqual(parity["spikes"], 7514795)
            self.assertEqual(parity["changed_batch_edges"], 1678378)
            self.assertEqual(parity["full_checkpoint_parity"], "passed")
            self.assertEqual(parity["checkpoint_restore_continuation"], "passed")
            self.assertEqual(r["threshold"][k], {"spikes":116508,"spike_mismatches":0,
                "max_abs_voltage_error":0.0,"checkpoint":"passed"})
            self.assertEqual(len(r["timing"][k]["samples_seconds"]),5)
            self.assertTrue(math.isclose(r["timing"][k]["steps_s"],256/statistics.median(r["timing"][k]["samples_seconds"])))
        ratios = [a/b for a,b in zip(r["timing"]["base"]["samples_seconds"],r["timing"]["bins"]["samples_seconds"])]
        self.assertEqual(ratios,r["paired"]["bins"]["ratios"])
        self.assertEqual(sum(x>1 for x in ratios),5)
        self.assertLess(statistics.median(ratios),1.05)
        self.assertEqual(r["selection"], {"selected":"base","qualified":False,"min_gain":1.05,"min_wins":4})
