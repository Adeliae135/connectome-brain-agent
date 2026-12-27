"""CPU-only guard for the immutable 131K free-T4 identity-budget evidence."""

import hashlib
import json
from pathlib import Path
import statistics
import unittest

from evaluation.native_cuda_budget_long_plan import admission, condition_spec, validate_report


ROOT = Path(__file__).resolve().parents[1]
RAW = "evaluation/results/native_cuda_budget_identity_long_131k_t4_qc.json"
META = "evaluation/results/native_cuda_budget_identity_long_131k_t4_provenance.json"
RAW_SHA = "58507bfd65847c283c64a377c569547de3dac700ac42024c1147b5e89ae19492"
META_SHA = "99710c2beb3d22a2a0181f8279cfcf8e6f8c821fed011fdb615c821eed32d4cc"
BLOBS = {
    "evaluation/native_cuda_learning_chunk.py": "230c1a831b5d4b47cf229a6de1998c5031e1eba5",
    "evaluation/native_cuda_dynamic_projection.py": "df753f9e6bfd3d5e6603d36e1eea8bcd553c1bb0",
    "evaluation/native_incoming_circuit.py": "fe49bb4cab64e69d5923f1805d45e8f528f743fd",
    "evaluation/native_cuda_budget_identity.py": "da7a3ff44b84d7d7e2ebb9094e7cf232e9d03d14",
    "evaluation/native_cuda_budget_long_benchmark.py": "29e2d81ec827c01a2f20efaf929c83bed31afaa0",
    "evaluation/native_cuda_budget_long_plan.py": "7d4758793108f40f1a9bb249226fd6bc7ce4301a",
    "tests/test_native_cuda_budget_long_plan.py": "6f0f98988283f13eef0dc426ac057e102817f584",
    "tests/test_native_cuda_budget_identity.py": "35e7eb456beb5eb318a298334c92efcb871f3cda",
}


class TestBudgetIdentity131KActualReport(unittest.TestCase):
    def test_immutable_bytes_and_checkout_policy(self):
        attrs = (ROOT / ".gitattributes").read_text().splitlines()
        for path, length, digest in ((RAW, 4086, RAW_SHA), (META, 2815, META_SHA)):
            self.assertIn(f"{path} -text", attrs)
            raw = (ROOT / path).read_bytes()
            self.assertEqual((len(raw), hashlib.sha256(raw).hexdigest()), (length, digest))

    def test_complete_provenance_and_measured_free_gates(self):
        m = json.loads((ROOT / META).read_bytes())
        r = json.loads((ROOT / RAW).read_bytes())
        spec = condition_spec(131072, 512, True)
        self.assertEqual(m["commit"], "82ece5473929d02eee1e6ec0b980a4bca775741b")
        self.assertEqual(m["tree"], "8d3b54c12c5153162a07306403cab87912d529fe")
        self.assertEqual(m["verified_git_blobs"], BLOBS)
        self.assertEqual(m["condition"], spec)
        self.assertEqual(r["condition"], spec)
        self.assertEqual((m["device"], r["environment"]["cuda_device_name"]),
                         ("Tesla T4", "Tesla T4"))
        self.assertEqual((m["status"], r["status"]), ("finished", "complete"))
        self.assertIs(m["profile"], False)
        self.assertIs(r["profile_requested"], False)
        self.assertEqual((m["deadline_seconds"], r["deadline_seconds"]), (600, 600))
        self.assertEqual([(c["name"], c["exit"]) for c in m["commands"]],
                         [(k, 0) for k in ("long-plan", "scale-preflight", "identity-cuda",
                                           "bounded-run", "report-gates")])
        p = m["early_memory_preflight"]
        self.assertEqual(p, admission(spec, p["original_plan"], p["host_available_bytes"],
                                     p["cuda_free_bytes"], p["cuda_total_bytes"]))
        self.assertIs(p["allowed"], True)
        self.assertTrue(validate_report(r))
        exact = r["preflight"]
        self.assertEqual(exact["host_required_bytes"], 7558135808)
        self.assertEqual(exact["cuda_required_bytes"], 7155482624)
        self.assertEqual(exact["original_plan"]["native_state_elements"], 6946816)
        self.assertEqual(exact["original_plan"]["native_state_limit"], 10000000)

    def test_actual_bounded_gain_and_full_exact_validation(self):
        r = json.loads((ROOT / RAW).read_bytes())
        v = r["validation"]
        self.assertEqual(v["compared_spike_positions"], 67108864)
        self.assertEqual(v["compared_analog_positions"], 268435456)
        self.assertEqual((v["native_chunks"], v["reference_tiles"]), (2, 8))
        self.assertEqual((v["spikes"], v["spike_mismatches"], v["changed_batch_edges"]),
                         (7471104, 0, 1678500))
        for name in ("native_signed_outputs_and_checkpoint", "base_restore", "identity_restore",
                     "independent_reference", "candidate_reference_via_exact_native"):
            self.assertEqual(v[name], "passed")
        for side in ("base", "identity"):
            self.assertEqual(r["threshold"][side]["spikes"], 58252)
            self.assertEqual(r["threshold"][side]["spike_mismatches"], 0)
            self.assertEqual(r["native_calls"][side],
                             dict(steps=2560, chunks=10, last_dispatches=1056, host_calls=1))
            self.assertAlmostEqual(r["steps_s"][side],
                                   512 / statistics.median(r["samples_seconds"][side]), places=10)
        observed = [a/b for a,b in zip(r["samples_seconds"]["base"],
                                      r["samples_seconds"]["identity"], strict=True)]
        self.assertEqual(observed, r["paired_ratios"])
        self.assertEqual(sum(x > 1 for x in observed), 5)
        self.assertEqual(sum(x >= 1.05 for x in observed), 5)
        self.assertAlmostEqual(statistics.median(observed) - 1, .1049189830601711, places=12)
        self.assertAlmostEqual(r["steps_s"]["identity"]/r["steps_s"]["base"] - 1,
                               .10086464230327952, places=12)
        self.assertIs(r["screen_qualified"], True)
        self.assertNotIn("budget_profile", r)


if __name__ == "__main__":
    unittest.main()
