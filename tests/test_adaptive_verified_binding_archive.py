"""Preserve exact bounded CPU reports; no timing-run or runtime adoption.

The historical microbenchmark JSON is not actual engine/GPU throughput.
The separate actual CPU continuation remains a mandatory CI test.
"""
import hashlib
import json
import math
from pathlib import Path
import statistics
import unittest

ROOT = Path(__file__).resolve().parents[1]
SOURCE_BLOBS = {
    "core/__init__.py": "53f3da0dbb0a9f04cc98b524bffe509185dda917",
    "core/_legacy/adaptive_dynamics.py": "928352bde523e8f6fc2327cfcc423e76763546f0",
    "core/_legacy/brain_state.py": "cd0ea154b8d1b777dd41aca8eae3291966ec37a0",
    "core/_legacy/delayed_pair_stdp.py": "4ef67397dff2d5faf791a16d4dab2f409b8c3d28",
    "core/_legacy/delayed_three_factor_stdp.py": "adfae430d5df159c7eeaf1bf2ca40d6af9ae2976",
    "core/_legacy/eligibility_traces.py": "6a687db1f50d78e02961207676db892510f0e917",
    "core/_legacy/heterogeneous_adex.py": "71fe334b904e7678f63a6080ca8026fb78310630",
    "core/_legacy/heterogeneous_adex_circuit.py": "3b92c15fabad0d4a3fc01381b03932cc6d8d8ad2",
    "core/_legacy/heterogeneous_adex_runtime_state.py": "510b953ed0242adbc8e6f0cd160a684f3d475378",
    "core/_legacy/sparse_connectivity.py": "a7870d426d7cbbe99f3db9380be639b92d1fc54e",
    "core/_legacy/synaptic_plasticity.py": "37a295d126c41af59dee604b85e8b0a0c85340ce",
    "core/connectivity/sparse_connectivity.py": "00e0a046ca188e1f0fa1ac3db8c90cb02c7e17b6",
    "core/dynamics/adaptive_dynamics.py": "fc5ca48c763301601bfe5e7469962593b2a97818",
    "core/dynamics/heterogeneous_adex.py": "f67ea2967343bb4ed25e7dec27a5fe2e2207b151",
    "core/dynamics/heterogeneous_adex_circuit.py": "fb3f43d84ffed2abf0539391c293c72ab313eea0",
    "core/dynamics/heterogeneous_adex_runtime_state.py": "52bd1333c10cc1ef9a26618acc44e408441bcfa6",
    "core/plasticity/delayed_pair_stdp.py": "ec5261594801194559354843a10d519c747d7309",
    "core/plasticity/delayed_three_factor_stdp.py": "563a2f8282c0aa63070a9d4de520f28c3773bc34",
    "core/plasticity/eligibility_traces.py": "aa45d4da9692426f17f691990c74e4130fa3a62d",
    "core/plasticity/synaptic_plasticity.py": "5a096c64e84ed4c38090d63c1a5881cdd636843a",
    "core/state/brain_state.py": "daad017e904e8d639baf3877da8beafcd471f0e2",
    "evaluation/adaptive_exact_field_storage.py": "52a5506477135a568e10d0d209d66cee5c010555",
    "scripts/adaptive_checkpoint_boundary_probe.py": "2c7ff4eb4e589cffd3243fc71b1a27cb44c0bf98",
    "scripts/adaptive_verified_binding_engine_probe.py": "a8a056b74945ce64dbace5cf6bfc53a2a47799b9",
    "scripts/adaptive_verified_binding_lifecycle.py": "239c80f3ab5944a3ca90b1479df7b37c66d899a7",
    "scripts/adaptive_weight_materialize_vectorized.py": "c9883f52c7a265ad39274f614abc4504ea0485a3",
    "scripts/adaptive_weight_vectorized_one_shot.py": "d5cda2c5c104d6b250959d0e9e17fceb758a43e7",
    "scripts/procedural_checkpoint_bridge.py": "3955750cd641716b5d35617e313f338b4ab270a8",
    "scripts/procedural_connectivity_proof.py": "4ed87c7163a0d342b087e2f433b02b7ce8269646",
    "tests/test_adaptive_verified_binding_engine.py": "61ca87d6797463ad93f8a3f0ee05d3cae805e6cd",
    "tests/test_adaptive_verified_binding_lifecycle.py": "4555e95a333380569ab901b4682d13c3b345ecd5",
    "tests/test_adaptive_weight_materialize_vectorized.py": "989c3788a4aff8df49282da5a2cc0cd6302d321b"
}
REPORTS = {
    "benchmarks/results/adaptive_verified_binding_lifecycle_cpu.json": {
        "sha256": "44248dafa972778cb3a34869f44143c85e7ad5b050c07b0244613762afb9aa72",
        "size": 15738
    },
    "benchmarks/results/adaptive_weight_vectorized_cpu.json": {
        "sha256": "bc9ffb54672b8fdf460a980a6db7ebdaf7f931ce7d07692bed5edc4c29692094",
        "size": 11948
    },
    "benchmarks/results/adaptive_weight_vectorized_one_shot_cpu.json": {
        "sha256": "b195e30f453c91d10afed1f7109c623a701636b5d0197e8ec6a191714a9019ee",
        "size": 5914
    }
}
ORDER = [["base", "candidate"], ["candidate", "base"],
         ["base", "candidate"], ["candidate", "base"], ["base", "candidate"]]
VECTORIZED_GRID = {(4096, "sparse"), (4096, "dense"),
                   (16384, "sparse"), (16384, "dense")}
LIFECYCLE_GRID = {(4096, "sparse"), (4096, "dense"),
                  (8192, "sparse"), (8192, "dense")}


class TestVerifiedBindingArchive(unittest.TestCase):
    def _report(self, name, kind):
        path = "benchmarks/results/" + name + ".json"
        raw = (ROOT / path).read_bytes()
        self.assertEqual(len(raw), REPORTS[path]["size"], path)
        self.assertEqual(hashlib.sha256(raw).hexdigest(),
                         REPORTS[path]["sha256"], path)
        d = json.loads(raw)
        self.assertEqual(d["kind"], kind)
        for tag in ("actual_engine", "actual_gpu", "default_change"):
            self.assertIs(d[tag], False)
        return d

    def _samples(self, trial, expected_qualified):
        self.assertEqual(trial["sample_order"], ORDER)
        samples = trial["times_ns"]
        self.assertEqual(set(samples), {"base", "candidate"})
        self.assertTrue(all(len(v) == 5 for v in samples.values()))
        for values in samples.values():
            self.assertTrue(all(type(v) is int and v > 0 for v in values))
        ratios = [a / b for a, b in zip(samples["base"], samples["candidate"], strict=True)]
        med = statistics.median(samples["base"]) / statistics.median(samples["candidate"])
        paired = statistics.median(ratios)
        wins = sum(v > 1 for v in ratios)
        qualified = med >= 1.05 and paired >= 1.05 and wins >= 4
        self.assertEqual(len(trial["paired_time_ratios"]), 5)
        for x, y in zip(trial["paired_time_ratios"], ratios, strict=True):
            self.assertTrue(math.isclose(x, y, rel_tol=1e-12))
        self.assertTrue(math.isclose(trial["median_time_ratio"], med, rel_tol=1e-12))
        self.assertTrue(math.isclose(trial["median_paired_ratio"], paired, rel_tol=1e-12))
        self.assertEqual(trial["faster_pairs"], wins)
        self.assertIs(trial["qualified"], qualified)
        self.assertIs(qualified, expected_qualified)
        self.assertIs(trial["exact_bytes_verified"], True)
        if "comparison_count" in trial:
            self.assertEqual(trial["comparison_count"], 5)
        return med, wins

    def _case_key(self, case, mode_key):
        slots, mode = case["slots"], case[mode_key]
        self.assertEqual(case["neurons"] * case["fanout"], slots)
        count = int(slots * (.01 if mode == "sparse" else .8))
        self.assertEqual(case["changed_count"], count)
        self.assertEqual(case["changed_ratio"], count / slots)
        return slots, mode

    def test_immutable_dependencies_and_measured_source_bytes(self):
        for path, expected in SOURCE_BLOBS.items():
            with self.subTest(path=path):
                raw = (ROOT / path).read_bytes()
                actual = hashlib.sha1(b"blob " + str(len(raw)).encode()
                                      + b"\0" + raw).hexdigest()
                self.assertEqual(actual, expected)

    def test_vectorized_hot_and_full_boundary_negative_control(self):
        data = self._report("adaptive_weight_vectorized_cpu",
                            "adaptive_vectorized_canonical_materialization_cpu_micro_v1")
        self.assertIs(data["prepare_excluded"], True)
        self.assertIs(data["production_memory"], False)
        self.assertEqual(data["qualification"], {"minimum_ratio": 1.05,
                                                 "minimum_faster_pairs": 4})
        self.assertEqual(len(data["cases"]), 4)
        seen = set()
        for c in data["cases"]:
            key = self._case_key(c, "resident_mode")
            seen.add(key)
            self.assertIs(c["exact_bits"], True)
            self.assertIs(c["cap_refusal_both"], True)
            self.assertEqual(c["canonical_weight_bytes"], 4 * c["slots"])
            self.assertEqual(c["packed_coexistence_lower_bound_bytes"],
                             c["packed_payload_bytes"] + 4 * c["slots"])
            self._samples(c["hot_reconstruction"], True)
            self._samples(c["full_original_validation_boundary"],
                          key != (16384, "dense"))
        self.assertEqual(seen, VECTORIZED_GRID)

    def test_initial_one_shot_all_negative(self):
        data = self._report("adaptive_weight_vectorized_one_shot_cpu",
                            "adaptive_vectorized_one_shot_control_cpu_v1")
        self.assertEqual(data["candidate_blob"],
                         SOURCE_BLOBS["scripts/adaptive_weight_materialize_vectorized.py"])
        self.assertEqual(len(data["cases"]), 4)
        seen = set()
        for c in data["cases"]:
            seen.add(self._case_key(c, "resident_mode"))
            median, _ = self._samples(c["one_shot_prepare_and_materialize"], False)
            self.assertLess(median, 1)
        self.assertEqual(seen, VECTORIZED_GRID)

    def test_lifecycle_all_twelve_groups_pass(self):
        data = self._report("adaptive_verified_binding_lifecycle_cpu",
                            "adaptive_verified_binding_lifecycle_cpu_v1")
        self.assertIs(data["original_bridge_encode_validation_retained"], True)
        self.assertIs(data["source_pins_checked_each_use"], True)
        self.assertEqual(len(data["cases"]), 4)
        seen = set()
        ratios = []
        for c in data["cases"]:
            seen.add(self._case_key(c, "mode"))
            self.assertIs(c["cap_refusal_verified"], True)
            self.assertGreater(c["owner_admission_ns_separate"], 0)
            self.assertEqual(c["retained_immutable_base_bytes"], 4 * c["slots"])
            self.assertGreaterEqual(c["packed_coexistence_lower_bound_bytes"],
                                    4 * c["slots"])
            for name in ("repeated_materialization", "amortized_new_state_epochs",
                         "fresh_binding_one_shot"):
                ratio, wins = self._samples(c[name], True)
                self.assertEqual(wins, 5)
                ratios.append(ratio)
        self.assertEqual(seen, LIFECYCLE_GRID)
        self.assertEqual(len(ratios), 12)
        self.assertGreater(min(ratios), 1.62)
        self.assertLess(max(ratios), 2.88)

    def test_detected_source_drift_closes_owner_permanently(self):
        # No actual source file mutation: inject the exact failure mode of
        # the source verification function. Original fixtures cover graph,
        # config, epoch and foreign-owner rejection separately.
        from unittest.mock import patch
        from scripts import adaptive_verified_binding_lifecycle as lifecycle
        from evaluation import adaptive_exact_field_storage as adaptive

        args, _, weight = lifecycle.proof_fixture()
        owner = lifecycle.VerifiedBindingOwner(*args)
        lease = owner.open_epoch(1, weight, *args)
        frame = owner.prepare(lease, weight, adaptive.SPARSE, *args)
        with patch.object(lifecycle, "verify_sources",
                          side_effect=RuntimeError("verified source drift")):
            with self.assertRaisesRegex(RuntimeError, "verified source drift"):
                owner.materialize(lease, frame, *args)
        self.assertFalse(owner.active)
        self.assertEqual(owner.retained_base_bytes, 0)
        with self.assertRaisesRegex(ValueError, "closed"):
            owner.open_epoch(2, weight, *args)


if __name__ == "__main__":
    unittest.main()
