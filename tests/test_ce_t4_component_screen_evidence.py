"""Static evidence-record checks only; never compile or execute CUDA."""
import hashlib
import json
from pathlib import Path
import re
import unittest


ROOT = Path(__file__).resolve().parents[1]
SUMMARY = ROOT / "evaluation/results/ce_t4_component_screen_20270101.json"
DOC = ROOT / "docs/CUDA_T4_COMPONENT_SCREEN_20270101.md"
SOURCE_PINS = {
    "native_learning": (
        "ce_native_learning.cu", 10188,
        "7d3c0a8badc7511f0751a0ea22ec3cd220954d9cce5d8da75ca48513255d101d",
    ),
    "active_projection": (
        "ce_active_projection.cu", 9910,
        "4ade9b50d7c9cc69cffa34f3b3977a9a43bfff6749df3e07e053c826fc46f1ea",
    ),
    "temporal_order_toy": (
        "ce_snn_toy.cu", 8150,
        "21d58b01f1ab81622d5b75fb4ecc5da47630dfbb5a698221aa50c56d747b5333",
    ),
}
ARMS = ("learned", "fixed", "zero", "shuffled", "raw", "centroid")
CONTROLS = ("fixed", "zero", "shuffled")
SNN_ARMS = ARMS[:4]
SOURCE_DIR = "evaluation/evidence/ce_t4_20270101/"


def load_summary():
    def unique(items):
        out = {}
        for key, value in items:
            if key in out:
                raise ValueError("duplicate evidence key")
            out[key] = value
        return out

    def no_constant(value):
        raise ValueError("invalid JSON constant: " + value)

    return json.loads(
        SUMMARY.read_text(encoding="ascii"),
        object_pairs_hook=unique,
        parse_constant=no_constant,
    )


def correct(score):
    return sum(score["correct_by_class"])


def original_positive_gate(seed_rows):
    """Non-reproducing aggregate gate arithmetic, not a CUDA simulation."""
    aggregate = {a: 0 for a in CONTROLS}
    seed_passes = []
    for row in seed_rows:
        scores = row["scores"]
        learned = scores["learned"]
        advantages = {a: correct(learned) - correct(scores[a]) for a in CONTROLS}
        for a in CONTROLS:
            aggregate[a] += advantages[a]
        seed_passes.append(
            correct(learned) >= 24
            and all(value >= 2 for value in advantages.values())
            and learned["updates"] > 0
            and learned["changed_weights"] > 0
            and all(value > 0 for value in learned["output_spikes"])
        )
    return seed_passes, aggregate, all(seed_passes) and all(
        value >= 10 for value in aggregate.values()
    )


class TestCudaT4RecordedEvidence(unittest.TestCase):
    def setUp(self):
        self.record = load_summary()
        self.experiments = self.record["experiments"]
        self.toy = self.experiments["temporal_order_toy"]

    def test_evidence_scope_and_no_new_run(self):
        self.assertEqual(
            self.record["schema"], "adelie-ce-t4-component-screen-evidence-v1"
        )
        self.assertEqual(self.record["experiment_date_utc"], "2027-01-01")
        self.assertEqual(self.record["integration_status"], "evidence_only")
        self.assertIs(self.record["runs_are_historical_one_use"], True)
        self.assertIs(self.record["new_cuda_run_performed"], False)
        self.assertEqual(
            self.record["scope_boundaries"],
            {"whole_project_cuda_qualified": False, "protected_pr_qualified": False,
             "live_agent_qualified": False, "biological_or_generalization_claim": False,
             "speed_or_throughput_claim": False, "hardware_comparison_claim": False},
        )
        self.assertEqual(set(self.experiments), set(SOURCE_PINS))

    def test_exact_source_bytes_and_sha256(self):
        for role, (name, size, sha) in SOURCE_PINS.items():
            with self.subTest(role=role):
                path = SOURCE_DIR + name
                self.assertEqual(self.experiments[role]["source"],
                                 {"path": path, "bytes": size, "sha256": sha})
                raw = (ROOT / path).read_bytes()
                self.assertEqual(len(raw), size)
                self.assertEqual(hashlib.sha256(raw).hexdigest(), sha)

    def test_program_exit_is_not_positive_toy_gate(self):
        expected = {
            "native_learning": "PASS_COMPONENT_ONLY",
            "active_projection": "PASS_ACTIVE_EMISSION_COMPONENT_ONLY",
            "temporal_order_toy": "TOY_SCREEN_NEGATIVE",
        }
        for role, classification in expected.items():
            with self.subTest(role=role):
                e = self.experiments[role]
                self.assertEqual(e["classification"], classification)
                for k in ("compiler_asm_returncode", "compiler_build_returncode",
                          "program_returncode"):
                    self.assertIs(type(e[k]), int)
                    self.assertEqual(e[k], 0)
                self.assertIs(e["rerun_performed"], False)
        self.assertIs(self.toy["positive_gate"]["positive_screen"], False)

    def test_native_fixture_only(self):
        e = self.experiments["native_learning"]
        self.assertEqual(e["fixture"], {
            "neurons": 4, "edges": 5, "delay_slots": 2, "rule_steps": 7,
            "budget_cases": 2, "exact_finite_fixture": True,
            "invalid_source_and_inherited_false": True,
            "protected_pr_qualification": False,
        })
        self.assertEqual(e["hardware"], {
            "reported_device": "Tesla T4", "required_compute_capability": "7.5",
            "reported_cuda_runtime": 12080,
        })

    def test_projection_fixture_only_and_no_timing(self):
        e = self.experiments["active_projection"]
        self.assertEqual(e["fixture"], {
            "neurons": 35, "edges": 10, "delay_slots": 4, "launches": 2,
            "exact_ring_bits": True, "invalid_row": True, "prior_false_retained": True,
            "timed": False, "full_pr_qualification": False,
        })
        self.assertIs(e["hardware"]["runtime_version_reported"], False)

    def test_toy_hardware_report_not_requested_compiler_inference(self):
        self.assertEqual(self.toy["hardware"], {
            "reported_device": "Tesla T4", "reported_compute_capability": "7.5",
            "reported_cuda_runtime": 12080, "reported_cuda_driver": 13000,
            "reported_nvcc": "12.8.93",
        })
        self.assertEqual(self.toy["compiler_requested"], "NVCC 12.8.1")

    def test_toy_seed_arm_roster_and_scored_count(self):
        rows = self.toy["per_seed"]
        self.assertEqual([r["seed"] for r in rows], [20270101, 20270102, 20270103])
        self.assertEqual(tuple(self.toy["arms"]), ARMS)
        self.assertEqual(self.toy["fixture"], {
            "snn_arms": 4, "baseline_arms": 2, "seeds": 3,
            "train_per_snn_arm_seed": 64, "eval_per_arm_seed": 32,
            "seed_arm_rows": 18, "scored_examples_total_across_arms": 576,
            "distinct_eval_examples_per_arm": 96, "independent_dataset_claim": False,
            "gpu_kernel_invocations": 1,
        })
        for row in rows:
            self.assertEqual(row["label_counts"], [16, 16])
            self.assertEqual(set(row["scores"]), set(ARMS))
        self.assertEqual(len(rows) * len(ARMS) * 32, 576)

    def test_per_seed_recomputed_aggregates(self):
        expected_correct = [
            {"learned": 32, "fixed": 0, "zero": 0, "shuffled": 0, "raw": 32, "centroid": 32},
            {"learned": 32, "fixed": 0, "zero": 0, "shuffled": 32, "raw": 32, "centroid": 32},
            {"learned": 32, "fixed": 16, "zero": 16, "shuffled": 32, "raw": 32, "centroid": 32},
        ]
        expected_ties = [
            {"learned": 0, "fixed": 32, "zero": 32, "shuffled": 16, "raw": 0, "centroid": 0},
            {"learned": 0, "fixed": 16, "zero": 16, "shuffled": 0, "raw": 0, "centroid": 0},
            dict.fromkeys(ARMS, 0),
        ]
        for row, ec, et in zip(self.toy["per_seed"], expected_correct, expected_ties, strict=True):
            for arm in ARMS:
                with self.subTest(seed=row["seed"], arm=arm):
                    score = row["scores"][arm]
                    counts = score["correct_by_class"]
                    self.assertEqual(len(counts), 2)
                    self.assertTrue(all(type(n) is int and 0 <= n <= 16 for n in counts))
                    self.assertIs(type(score["ties"]), int)
                    self.assertTrue(0 <= score["ties"] <= 32)
                    self.assertLessEqual(correct(score) + score["ties"], 32)
                    self.assertEqual(correct(score), ec[arm])
                    self.assertEqual(score["ties"], et[arm])

    def test_frozen_eval_and_learning_control_metadata(self):
        for row in self.toy["per_seed"]:
            for arm in SNN_ARMS:
                s = row["scores"][arm]
                self.assertIs(s["frozen_eval"], True)
                self.assertGreater(s["eligible"], 0)
                self.assertTrue(all(i > 0 for i in s["hidden_spikes"]))
            for arm in ("fixed", "zero"):
                s = row["scores"][arm]
                self.assertEqual(s["updates"], 0)
                self.assertEqual(s["changed_weights"], 0)
        self.assertEqual([r["scores"]["learned"]["updates"]
                          for r in self.toy["per_seed"]], [3, 2, 2])
        self.assertEqual([r["scores"]["learned"]["changed_weights"]
                          for r in self.toy["per_seed"]], [16, 16, 8])

    def test_totals_and_shuffled_control_ties(self):
        rows = self.toy["per_seed"]
        calculated = {a: sum(correct(r["scores"][a]) for r in rows) for a in ARMS}
        ties = {a: sum(r["scores"][a]["ties"] for r in rows) for a in ARMS}
        self.assertEqual(calculated, self.toy["totals_correct"])
        self.assertEqual(calculated, {
            "learned": 96, "fixed": 16, "zero": 16, "shuffled": 64,
            "raw": 96, "centroid": 96,
        })
        self.assertEqual(ties, self.toy["total_ties"])
        self.assertEqual(ties, {
            "learned": 0, "fixed": 48, "zero": 48, "shuffled": 16, "raw": 0, "centroid": 0,
        })

    def test_frozen_positive_gate_recomputed_negative(self):
        rows = self.toy["per_seed"]
        for row in rows:
            scores = row["scores"]
            advantages = {a: correct(scores["learned"]) - correct(scores[a]) for a in CONTROLS}
            self.assertEqual(row["learned_minus_controls"], advantages)
        seed_passes, aggregate, positive = original_positive_gate(rows)
        self.assertEqual(seed_passes, [True, False, False])
        self.assertEqual([r["seed_positive_gate"] for r in rows], seed_passes)
        self.assertEqual(aggregate, {"fixed": 80, "zero": 80, "shuffled": 32})
        self.assertEqual(self.toy["aggregate_advantage"], aggregate)
        self.assertIs(positive, False)
        self.assertEqual(self.toy["positive_gate"], {
            "learned_min_correct_per_seed": 24,
            "min_advantage_per_seed_over_each_control": 2,
            "min_aggregate_advantage_over_each_control": 10,
            "learned_updates_changed_weights_and_outputs_required": True,
            "technical_returncode_zero_required": True,
            "all_seed_gates_pass": False,
            "aggregate_advantages_pass": True,
            "positive_screen": False,
        })

    def test_manufactured_control_failure_cannot_qualify(self):
        # Invented scores for arithmetic only: a perfect learner still fails
        # a per-seed tied shuffled control even if aggregate advantage passes.
        row = {"scores": {
            "learned": {"correct_by_class": [16,16], "updates": 1,
                        "changed_weights": 1, "output_spikes": [1,1]},
            "fixed": {"correct_by_class": [0,0]},
            "zero": {"correct_by_class": [0,0]},
            "shuffled": {"correct_by_class": [16,16]},
        }}
        seed_passes, aggregate, positive = original_positive_gate([row])
        self.assertEqual(seed_passes, [False])
        self.assertEqual(aggregate["shuffled"], 0)
        self.assertIs(positive, False)

    def test_no_raw_predictions_or_private_receipt_identifiers(self):
        raw = SUMMARY.read_text(encoding="ascii")
        for key in ("truth", "pred", "predictions", "claim_library_id",
                    "user_authorization", "scope_key", "claim_time_utc"):
            self.assertNotIn(f'"{key}"', raw)
        self.assertIsNone(re.search(r'"[01x]{32}"', raw))
        paths = [SUMMARY, DOC] + [ROOT / (SOURCE_DIR + v[0]) for v in SOURCE_PINS.values()]
        for path in paths:
            with self.subTest(path=path.name):
                text = path.read_text(encoding="utf-8")
                self.assertIsNone(re.search(r'libfile_[0-9a-f]{32}', text))
                self.assertNotIn("/workspace/", text)
                self.assertNotIn("/home/agent/", text)
                self.assertIsNone(re.search(r'(?:ghp_|github_pat_)[A-Za-z0-9_]{12,}', text))

    def test_document_preserves_negative_and_component_boundaries(self):
        text = DOC.read_text(encoding="utf-8")
        for marker in ("PASS_COMPONENT_ONLY", "PASS_ACTIVE_EMISSION_COMPONENT_ONLY",
                       "TOY_SCREEN_NEGATIVE", "576 scored outcomes",
                       "no experiment is", "No timing or performance"):
            self.assertIn(marker.lower(), text.lower())


if __name__ == "__main__":
    unittest.main()
