"""Keep the original host-only evidence separate from actual GPU qualification."""
import hashlib
import json
from pathlib import Path
import unittest

from evaluation import metal_deferred_zero_reward_emission as proof

ROOT = Path(__file__).resolve().parents[1]
RECEIPT = ROOT / "benchmarks/results/metal_deferred_zero_reward_emission_host.json"
RECEIPT_SHA = "2ffbee4de3fed1cd5a2c996faf906acf626b15aa7b5d31e2c7bb009ff28ebae6"


class DeferredEmissionEvidenceArchive(unittest.TestCase):
    def test_original_host_receipt_and_scope(self):
        raw = RECEIPT.read_bytes()
        self.assertEqual(hashlib.sha256(raw).hexdigest(), RECEIPT_SHA)
        evidence = json.loads(raw)
        for key in ("actual_mps", "actual_torch", "runtime_integration", "timing_collected"):
            self.assertIs(evidence[key], False)
        self.assertEqual(evidence["tests_passed"], 3)
        self.assertEqual(evidence["exhaustive_schedule_strings"], 9840)
        for name, digest in evidence["source_sha256"].items():
            self.assertEqual(hashlib.sha256((ROOT / name).read_bytes()).hexdigest(), digest)
        rows = evidence["rows"]
        self.assertEqual(len(rows), 3)
        self.assertEqual(
            [json.loads(line.removeprefix("DEFERRED_EMIT_HOST ")) for line in evidence["raw_marker_lines"]],
            rows,
        )
        for row in rows:
            size = row["shader_declared_neurons"]
            self.assertEqual(row["base_shader_sha256"], proof.APPROVED_BASE_SHADER_SHA256[size])
            self.assertEqual(row["derived_shader_sha256"], proof.APPROVED_DEFERRED_SHADER_SHA256[size])
            self.assertIs(row["exact_all_chunk_outputs_and_restored_state"], True)
            self.assertEqual(row["host_neurons"], 64)
            self.assertEqual(row["analog_positions"], 4 * row["spike_positions"])
            self.assertEqual(row["spike_positions"], 64 * row["steps"])
        for key, total in evidence["totals"].items():
            self.assertEqual(sum(row[key] for row in rows), total)
        schedule = evidence["original_512_256_schedule"]
        self.assertIs(schedule["actual_hardware_calls_measured"], False)
        self.assertEqual(schedule["original_all_native_calls"] - schedule["logical_removed_emission_calls"],
                         schedule["logical_candidate_all_native_calls"])
        self.assertEqual(schedule["logical_removed_emission_calls"], 446)


if __name__ == "__main__":
    unittest.main()
