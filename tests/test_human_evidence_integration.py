"""Mandatory byte/semantic preservation tests for three isolated human evidence sets.

Only committed aggregate/synthetic data and the scripts' deterministic self-tests
are exercised. No source acquisition, real fitting, or synthetic training replay.
"""
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
L1 = "evaluation/results/human_l1_processed_prior.json"
MECH = "evaluation/results/human_fitting_mechanistic_diagnostic.json"
SEARCH = "evaluation/results/human_adex_pattern_search.json"
L1_DOC = "docs/HUMAN_L1_PROCESSED_PRIOR.md"
MECH_DOC = "docs/HUMAN_FITTING_MECHANISTIC_DIAGNOSTIC.md"
SEARCH_DOC = "docs/HUMAN_ADEX_PATTERN_SEARCH.md"
HASHES = {
    L1_DOC: "2adc8b1969f19649e2dde1be2552597c478a12496eda2446bac020c184725a96",
    "scripts/human_l1_processed_prior.py": "4b55188fc17c40c915418a15592304d513962de32d63cc08b226488f3e2ca85d",
    L1: "8715a7877dd7bb567e6ca202bd07a0c870d49b458acc84d27a55fb199b07e6bb",
    MECH_DOC: "87c9de717badddbccae2e035aabf929ce485e109ebab67af29e45ceefd8c1d3c",
    "scripts/human_fitting_mechanistic_diagnostic.py": "9f18129bf2c1e9f7b2089d4d1547be31b01953afae91a21e0962068c4863b69e",
    MECH: "14ad1291e297403e08ee1c228b14f24d064db6edbb6bfbffd7dec01a2029b97c",
    SEARCH_DOC: "0f190516c5f96d49d2e9dd5cf6679298962255407fd791f9cee67abbc8c42cff",
    "scripts/human_adex_pattern_search.py": "fc380f6187492143f2fc6096ca8b064eb3f8a14bf4b030070743d21542f85fca",
    SEARCH: "f3715c041920c46474603396bf58e92750f890b2d085343c71fd01baedfa3ca4",
}
BASE = "769079b1b17ce27b69c729f49a86e4fc30f02a69"
SOURCE_BLOBS = {
    "additional_active.py": "bb6b15afc97e8516ae1d06f8b1acd501cce7a962",
    "l1_voltage_calibration.py": "a8ccdc480a68bb276f49639bf617912c577f79be",
    "l1_active_calibration.py": "0a870d761e540c31f684c1557d4f86260b43c62c",
}
FORBIDDEN_KEYS = {
    "spec_id", "specimen_id", "sample_id", "subject_id", "donor_id",
    "patient_id", "participant_id", "clinical", "demographics",
    "waveform", "raw_waveform", "spikes_ms", "response_mV", "sample_times_ms",
}


def reject_nonfinite(value):
    raise ValueError("invalid JSON number: " + value)


def walk_keys(obj):
    if isinstance(obj, dict):
        for key, val in obj.items():
            yield key
            yield from walk_keys(val)
    elif isinstance(obj, list):
        for child in obj:
            yield from walk_keys(child)


def strict_criteria(metrics):
    actual = metrics["actual_spike_count"]
    predicted = metrics["predicted_spike_count"]
    count_error = abs(actual - predicted)
    assert metrics["count_absolute_error"] == count_error
    silent = actual == predicted == 0
    latency = metrics["first_spike_abs_error_ms"]
    count_ok = count_error <= max(2, .2 * actual)
    latency_ok = silent or (latency is not None and latency <= 10.)
    event_ok = metrics["event_f1_5ms"] >= .5
    voltage = metrics["subthreshold_rmse_mV"]
    voltage_ok = metrics["subthreshold_coverage"] >= .5 and voltage is not None and voltage <= 5.
    return {
        "step_pA": metrics["step_pA"], "sweep_number": metrics["sweep_number"],
        "count_ok": bool(count_ok), "latency_ok": bool(latency_ok),
        "latency_not_applicable": bool(silent), "event_ok": bool(event_ok),
        "voltage_ok": bool(voltage_ok), "pass": bool(count_ok and latency_ok and event_ok and voltage_ok),
    }


def score_summary(rows):
    return {
        "passed": sum(r["criteria"]["pass"] for r in rows),
        "spiking": sum(r["metrics"]["actual_spike_count"] > 0 for r in rows),
        "spiking_passed": sum(r["criteria"]["pass"] and r["metrics"]["actual_spike_count"] > 0 for r in rows),
        "missed_firing": sum(r["metrics"]["actual_spike_count"] > 0 and r["metrics"]["predicted_spike_count"] == 0 for r in rows),
        "false_firing": sum(r["metrics"]["actual_spike_count"] == 0 and r["metrics"]["predicted_spike_count"] > 0 for r in rows),
    }


class HumanEvidenceIntegration(unittest.TestCase):
    @staticmethod
    def read_bytes(path):
        return (ROOT / path).read_bytes()

    def receipt(self, path):
        result = json.loads(self.read_bytes(path), parse_constant=reject_nonfinite)
        self.assertFalse(FORBIDDEN_KEYS.intersection(walk_keys(result)))
        return result

    def test_exact_preserved_bytes_and_scoped_attributes(self):
        for path, expected in HASHES.items():
            with self.subTest(path=path):
                self.assertEqual(hashlib.sha256(self.read_bytes(path)).hexdigest(), expected)
        attr_lines = set(self.read_bytes(".gitattributes").decode("utf-8").splitlines())
        self.assertTrue(all(path + " -text" in attr_lines for path in HASHES))

    def test_processed_l1_provenance_and_counts(self):
        r = self.receipt(L1)
        self.assertEqual(r["kind"], "human_l1_author_processed_strict_cohort_descriptive_v1")
        self.assertEqual(r["source_commit"], "7777857c1b89b19735e45fd9c9bd7493cc1d805c")
        self.assertEqual(r["reference_manifest_git_blob"], "e2aa28d40f72de74ed260f249b7f90cbe917b727")
        expected_files = {
            "data/human_l1_dataset_strict.csv": (1142487, "796ec3113f7a07c4e65f49df8866ccff64876f34", "506e860b2301081edc2276c3c709f7b4566008225004babca92da99e11083cca"),
            "data/RawFeatureWide_human+derivatives.csv": (50249, "84d565c3fcfd58678e085e0ff8e9171c62a5b94d", "f2a9db64c19de7fbd26ccfe28a2ffa003f2581650ea0ca5f155f7306cb0139d7"),
            "data/ps_human.RData": (12520495, "f2f8a6de0db52b48f06383533c35758a72bbd6ef", "e1da2c32e40665f046c93753c9453e780a043ae740720f4127dfadf3339fa28d"),
        }
        self.assertEqual({k: (v["bytes"], v["git_blob_sha1"], v["sha256"]) for k, v in r["source_files"].items()}, expected_files)
        self.assertEqual(sum(v[0] for v in expected_files.values()), r["total_verified_bytes"])
        self.assertEqual(r["total_verified_bytes"], 13_713_231)
        self.assertIs(r["expression_matching_performed"], False)
        self.assertIn("expression data NOT decoded", r["scope"])
        self.assertIn("exact export transformation chain unverified", r["unit_status"])
        self.assertEqual((r["strict_rows"], r["morphology_source_rows"], r["author_qc_long_square_rows"],
                          r["author_qc_morphology_matched"]), (272,86,208,48))
        group = r["strict_ephys"]
        self.assertEqual((group["n"], group["joint_complete"]), (208,207))
        self.assertEqual(group["features"]["input_resistance"]["missing"], 1)
        self.assertEqual(group["features"]["tau"]["missing"], 0)
        self.assertEqual(group["features"]["rheobase_i"]["missing"], 0)
        self.assertEqual(len(r["type_summaries"]), 6)
        named = sum(v["n"] for v in r["type_summaries"].values())
        self.assertEqual((named, r["unknown_type_rows"], r["suppressed_rows"], r["suppressed_type_count"]), (169,14,25,4))
        self.assertEqual(named+r["unknown_type_rows"]+r["suppressed_rows"], group["n"])
        self.assertEqual(r["unknown_type_summary"]["n"], r["unknown_type_rows"])
        for g in [group, r["unknown_type_summary"], *r["type_summaries"].values()]:
            self.assertGreaterEqual(g["joint_complete"], 10)
            self.assertEqual(set(g["features"]), {"input_resistance","tau","rheobase_i"})
            for feat in g["features"].values():
                self.assertEqual(feat["present"]+feat["missing"], g["n"])
                self.assertLessEqual(g["joint_complete"], feat["present"])
                q = feat["q25_median_q75"]
                self.assertTrue(all(math.isfinite(x) for x in q) and q == sorted(q))
            self.assertTrue(all(v is None or -1. <= v <= 1. for v in g["complete_spearman"].values()))
        self.assertAlmostEqual(group["complete_spearman"]["input_resistance__rheobase_i"], -.6480853037282059)
        doc = self.read_bytes(L1_DOC).decode("utf-8")
        self.assertIn("194 source-QC long-square ephys", doc)
        self.assertIn("**208**", doc)
        self.assertIn("not replayed on the raw inputs", doc)
        self.assertIn("not decoded", doc)
        self.assertIn("do not assign units or compute capacitance", doc)
        self.assertIn("No model integration or promotion", r["limits"])

    def test_mechanistic_receipt_and_strict_gates(self):
        r = self.receipt(MECH)
        self.assertEqual(r["status"], "synthetic_only")
        self.assertEqual(r["human_waveform_count"], 0)
        self.assertIs(r["model_promotion"], False)
        self.assertEqual(r["source_base"], BASE)
        self.assertEqual({k:r["source_git_blobs"][k] for k in SOURCE_BLOBS}, SOURCE_BLOBS)
        self.assertEqual(r["unit_tests"], {"passed":4,"failed":0})
        cases = r["positive_controls"]
        self.assertEqual(len(cases), 2)
        self.assertEqual(cases[0]["truth"], [-50.,2.,-65.,2.,100.,20.])
        self.assertEqual(cases[1]["truth"], [-54.,1.3,-61.,1.1,170.,35.])
        for c in cases:
            self.assertEqual(c["oracle_training_loss"], 0.)
            self.assertEqual(c["heldout_levels_pA"], [20,50,80,110])
            self.assertFalse(set(c["train_levels_pA"]) & set(c["heldout_levels_pA"]))
            for label in ("oracle","fitted"):
                rows = c[label]
                self.assertEqual(len(rows), 4)
                for row in rows:
                    self.assertEqual(row["criteria"], strict_criteria(row["metrics"]))
                self.assertEqual(c[label+"_summary"], score_summary(rows))
        self.assertEqual(cases[0]["selected_training_loss"], 0.)
        self.assertEqual(cases[0]["fitted_summary"]["passed"], 4)
        self.assertEqual(cases[1]["oracle_summary"]["passed"], 4)
        self.assertEqual(cases[1]["fitted_summary"]["passed"], 3)
        self.assertEqual(cases[1]["fitted_summary"]["spiking_passed"], 2)
        self.assertAlmostEqual(cases[1]["selected_training_loss"], .3210302735580848)
        bad = cases[1]["fitted"][2]
        self.assertEqual(bad["metrics"]["step_pA"], 80.)
        self.assertEqual(bad["metrics"]["count_absolute_error"], 0)
        self.assertAlmostEqual(bad["metrics"]["first_spike_abs_error_ms"], .7)
        self.assertAlmostEqual(bad["metrics"]["event_f1_5ms"], .1)
        self.assertFalse(bad["criteria"]["event_ok"])
        self.assertFalse(bad["criteria"]["pass"])

    def test_mechanistic_collision_arithmetic(self):
        r = self.receipt(MECH)["reduced_input_collision"]
        self.assertEqual(r["fixed_observable_pairs"], 12)
        self.assertEqual(r["point_identical_voltage_event_pairs"], 12)
        self.assertIs(r["two_compartment_repeat_exact"], True)
        self.assertEqual(r["latent_dendrite_initial_mV"], [-80.,-50.])
        self.assertEqual([p["step_pA"] for p in r["pairs"]], list(range(10,121,10)))
        first_total = count_total = 0
        for pair in r["pairs"]:
            a,b = pair["spike_counts"]
            f,g = pair["first_ms"]
            self.assertEqual((f is None, g is None), (a==0, b==0))
            diff = abs(f-g) if a and b else None
            self.assertEqual(pair["both_fired_first_difference_ms"], diff)
            presence = bool(a) != bool(b)
            impossible = presence or (diff is not None and diff > 20.)
            self.assertEqual(pair["presence_mismatch"], presence)
            self.assertEqual(pair["first_gate_impossible_for_identical_prediction"], impossible)
            intervals = [[max(0,math.ceil(n-max(2.,.2*n))), math.floor(n+max(2.,.2*n))] for n in (a,b)]
            self.assertEqual(pair["count_intervals"], intervals)
            count_impossible = max(i[0] for i in intervals) > min(i[1] for i in intervals)
            self.assertEqual(pair["count_gate_impossible_for_identical_prediction"], count_impossible)
            first_total += impossible
            count_total += count_impossible
        self.assertEqual((first_total,count_total), (5,0))
        self.assertEqual((r["first_gate_impossible_pairs"],r["count_gate_impossible_pairs"]), (5,0))

    def test_negative_search_abstention(self):
        r = self.receipt(SEARCH)
        self.assertEqual(r["status"], "synthetic_only")
        self.assertEqual(r["human_waveform_count"], 0)
        self.assertIs(r["model_promotion"], False)
        self.assertEqual(r["source_base"], BASE)
        self.assertEqual(r["source_git_blobs"], {"data/empirical/human_patchseq/"+k:v for k,v in SOURCE_BLOBS.items()})
        self.assertEqual(r["prior_mechanistic_review_commit"], "cb07ca429ed263a5218f13e513e58f899aefd582")
        self.assertEqual(r["unit_tests"], {"passed":4,"failed":0})
        self.assertEqual(r["policy"], {
            "same_model": True, "same_loss": True, "equal_candidate_budget": True,
            "strict_gates_unchanged": True, "validation_waveforms_generated": 0,
            "test_waveforms_generated": 0, "human_fit": False, "adopt": False,
        })
        self.assertEqual(r["validation"], {"status":"not_generated"})
        self.assertEqual(r["test"], {"status":"not_generated"})
        levels = [r[k] for k in ("train_levels_pA","validation_levels_planned_pA","test_levels_planned_pA")]
        self.assertEqual(sorted(x for g in levels for x in g), list(range(15,126,10)))
        cases = r["training_cases"]
        self.assertEqual([c["case"] for c in cases], list(range(1,7)))
        strict_wins = 0
        regressions = 0
        for c in cases:
            self.assertEqual(c["status"],"compared")
            self.assertEqual(c["oracle_loss"],0.)
            self.assertEqual(c["control_candidate_evaluations"],386)
            self.assertEqual(c["candidate_evaluations"],386)
            strict_wins += c["control_loss"] > 0 and c["candidate_loss"] < c["control_loss"]-1e-12
            regressions += c["candidate_loss"] > c["control_loss"]+1e-12
            rounds = [x["loss"] for x in c["rounds"]]
            self.assertEqual([x["round"] for x in c["rounds"]], list(range(8)))
            trajectory = [c["candidate_global_loss"], *rounds]
            self.assertTrue(all(a>=b for a,b in zip(trajectory,trajectory[1:])))
            self.assertAlmostEqual(rounds[-1],c["candidate_loss"])
            for label in ("control_training_gate","candidate_training_gate"):
                g=c[label]
                self.assertEqual(g["all"],6)
                self.assertEqual(g["spiking"]+g["silent"],g["all"])
                self.assertEqual(g["strict_spiking_pass"]+g["strict_silent_pass"],g["strict_pass"])
                self.assertLessEqual(g["strict_spiking_pass"],g["spiking"])
                self.assertLessEqual(g["strict_silent_pass"],g["silent"])
        self.assertEqual((strict_wins,regressions),(4,2))
        self.assertEqual(r["training_gate"], {"strict_wins":4,"all_compared":True,
                                               "no_loss_regressions":False,"qualified":False})
        self.assertAlmostEqual(sum(c["control_loss"] for c in cases)/6,.7072320060302729)
        self.assertAlmostEqual(sum(c["candidate_loss"] for c in cases)/6,.6518498208685902)
        self.assertEqual(sum(c["control_training_gate"]["strict_spiking_pass"] for c in cases),6)
        self.assertEqual(sum(c["candidate_training_gate"]["strict_spiking_pass"] for c in cases),9)

    def test_preserved_helper_self_tests_are_discovered(self):
        # Standard cross-platform Architecture CI already installs numpy/scipy.
        # Execute exact script bytes via stdin in self-test mode only. Never invoke
        # --reference-root or --source-root, which would run fitting or read source.
        env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1", OPENBLAS_NUM_THREADS="1",
                   PYTHONIOENCODING="utf-8")
        for script, n in (
            ("scripts/human_l1_processed_prior.py",6),
            ("scripts/human_fitting_mechanistic_diagnostic.py",4),
            ("scripts/human_adex_pattern_search.py",4),
        ):
            with self.subTest(script=script):
                # Explicit utf-8 decode/compile avoids platform default stdin encodings.
                code = "import sys; exec(compile(sys.stdin.buffer.read().decode('utf-8'), '<preserved-self-test>', 'exec'))"
                proc = subprocess.run([sys.executable,"-B","-c",code,"--self-test"],
                                      input=self.read_bytes(script), capture_output=True,
                                      env=env, timeout=60, check=False)
                self.assertEqual(proc.returncode,0,proc.stderr.decode("utf-8",errors="replace"))
                self.assertIn(f"Ran {n} tests".encode(), proc.stderr)


if __name__ == "__main__":
    unittest.main()
