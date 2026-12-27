"""Exact archived CPU generator evidence, not a production runtime strategy.

Recompute the historical arithmetic; do not rerun timing, import the
engine, execute a generated AST, or promote the candidate here.
"""
import ast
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
    "scripts/procedural_canonical_generation.py": "128d9d09cf192347a0f3e27b745fae9081e6c8f4",
    "scripts/procedural_canonical_generation_probe.py": "da16c9921453fa47f653cc8547c959a724b39cb7",
    "scripts/procedural_checkpoint_bridge.py": "3955750cd641716b5d35617e313f338b4ab270a8",
    "scripts/procedural_connectivity_proof.py": "4ed87c7163a0d342b087e2f433b02b7ce8269646",
    "tests/test_procedural_canonical_generation.py": "c4d6f5972484ef202302e8989173b48836848095",
    "tests/test_procedural_canonical_generation_engine.py": "858c1b0bd532c995071f99cbcef7781973a3818a"
}
RAW_PATH = "benchmarks/results/procedural_canonical_generation_cpu.json"
RAW_SHA256 = "8fff0c7b537b490ea8ad799d1b82096abdc5b001c278aa3c54283e20a4fa14ae"
VARIANT_SHA256 = "823f8a6ba9a6863da5c45b92b96ddbadca964f3f5b077c516eecd987696f0db3"
BRIDGE = "scripts/procedural_checkpoint_bridge.py"
PROOF = "scripts/procedural_connectivity_proof.py"


class TestCanonicalGenerationArchive(unittest.TestCase):
    def _raw(self):
        raw = (ROOT / RAW_PATH).read_bytes()
        self.assertEqual(len(raw), 21144)
        self.assertEqual(hashlib.sha256(raw).hexdigest(), RAW_SHA256)
        data = json.loads(raw)
        self.assertEqual(data["scope"],
                         "bounded synthetic CPU canonical generation and full v1 section boundary; not production engine/biological/GPU/SSD")
        self.assertEqual(data["repeats"], 5)
        self.assertEqual(data["correctness_tests_passed"], 5)
        self.assertEqual(data["source_blobs"],
                         {p: SOURCE_BLOBS[p] for p in (BRIDGE, PROOF)})
        self.assertEqual(data["test_only_generator_variant_sha256"], VARIANT_SHA256)
        self.assertEqual(data["threshold"],
                         {"paired_median_ratio": 1.05, "ratio": 1.05, "wins": 4})
        return data

    def test_exact_original_and_measured_sources(self):
        for path, expected in SOURCE_BLOBS.items():
            with self.subTest(path=path):
                raw = (ROOT / path).read_bytes()
                blob = hashlib.sha1(b"blob " + str(len(raw)).encode() + b"\0" + raw).hexdigest()
                self.assertEqual(blob, expected)

    def test_test_only_variant_hash_and_unchanged_AST(self):
        # Independently reconstruct and parse the historical test module
        # without compiling/executing it or replacing the original module.
        raw = (ROOT / BRIDGE).read_bytes()
        old = ast.parse(raw)
        indices = [i for i, node in enumerate(old.body)
                   if isinstance(node, ast.FunctionDef) and node.name == "generated_arrays"]
        self.assertEqual(len(indices), 1)
        i = indices[0]
        lines = raw.splitlines(keepends=True)
        original = old.body[i]
        replacement = (b"def generated_arrays(spec):\n"
                       b"    from scripts.procedural_canonical_generation import generated_arrays_exact\n"
                       b"    return generated_arrays_exact(spec)\n")
        variant = (b"".join(lines[:original.lineno-1]) + replacement
                   + b"".join(lines[original.end_lineno:]))
        self.assertEqual(hashlib.sha256(variant).hexdigest(), VARIANT_SHA256)
        parsed = ast.parse(variant)
        self.assertEqual(len(parsed.body), len(old.body))
        for j in range(len(old.body)):
            expected = ast.parse(replacement).body[0] if j == i else old.body[j]
            self.assertEqual(ast.dump(parsed.body[j]), ast.dump(expected))

    def _same(self, a, b):
        self.assertTrue(math.isclose(a, b, rel_tol=1e-12, abs_tol=0.0))

    def _trial(self, trial):
        rows = trial["raw_pairs"]
        self.assertEqual([r["order"] for r in rows], ["AB", "BA", "AB", "BA", "AB"])
        for row in rows:
            self.assertTrue(all(math.isfinite(row[k]) and row[k] > 0
                                for k in ("original_ms", "candidate_ms", "speedup")))
            self._same(row["speedup"], row["original_ms"] / row["candidate_ms"])
        old = statistics.median(r["original_ms"] for r in rows)
        new = statistics.median(r["candidate_ms"] for r in rows)
        ratio = old / new
        paired = statistics.median(r["original_ms"] / r["candidate_ms"] for r in rows)
        wins = sum(r["original_ms"] > r["candidate_ms"] for r in rows)
        self._same(trial["original_median_ms"], old)
        self._same(trial["candidate_median_ms"], new)
        self._same(trial["ratio"], ratio)
        self._same(trial["paired_median_ratio"], paired)
        self.assertEqual(trial["wins"], wins)
        self.assertEqual(wins, 5)
        self.assertTrue(ratio >= 1.05 and paired >= 1.05 and wins >= 4)
        self.assertIs(trial["qualified"], True)
        return ratio

    def test_all_fifteen_timing_groups_preserved(self):
        data = self._raw()
        self.assertEqual(len(data["cases"]), 3)
        axes = [(1024, 4), (2048, 8), (4096, 16)]
        ratios = []
        for c, (n, fanout) in zip(data["cases"], axes, strict=True):
            slots = n * fanout
            self.assertEqual(c["spec"], {"n": n, "fanout": fanout,
                                         "n_exc": n * 9 // 10, "seed": 0x20261227})
            self.assertEqual(c["slots"], slots)
            self.assertEqual(c["final_graph_array_nbytes"], 29 * slots)
            ratios.append(self._trial(c["generation"]))
            self.assertEqual(len(c["boundaries"]), 2)
            for b, fraction in zip(c["boundaries"], (.01, .8), strict=True):
                count = int(slots * fraction)
                self.assertEqual(b["changed_count"], count)
                self.assertEqual(b["fraction"], count / slots)
                self.assertEqual(b["mode"], "sparse_absolute_bits"
                                 if 8 * count < 4 * slots else "dense_absolute_bits")
                ratios.append(self._trial(b))
                ratios.append(self._trial(b["existing_binding_full_pack_unpack"]))
        self.assertEqual(len(ratios), 15)
        self.assertGreater(min(ratios), 3.49)
        self.assertLess(max(ratios), 3.86)

    def test_trace_peak_is_separate_not_process_ram(self):
        data = self._raw()
        for c in data["cases"]:
            peak = c["generator_tracemalloc_peak_bytes"]
            self.assertEqual(peak["scope"], "single traced call; no process RSS/VRAM claim")
            self.assertGreater(peak["original"], peak["candidate"])
            self.assertGreaterEqual(peak["candidate"], c["final_graph_array_nbytes"])
        largest = data["cases"][-1]
        self.assertEqual(largest["slots"], 65536)
        self.assertEqual(largest["final_graph_array_nbytes"], 1900544)
        peak = largest["generator_tracemalloc_peak_bytes"]
        reduction = 1 - peak["candidate"] / peak["original"]
        self.assertAlmostEqual(reduction * 100, 82.5138, places=2)


if __name__ == "__main__":
    unittest.main()
