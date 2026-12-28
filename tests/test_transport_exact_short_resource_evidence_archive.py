"""Inert historical synthetic receipt checks. No candidate or native imports."""
from pathlib import Path
import hashlib
import json
import re
import unittest

ROOT = Path(__file__).resolve().parents[1]
ARCHIVE = ROOT / "data/empirical/human_patchseq/archive/transport_exact_short_resource_evidence"
BASE = ROOT / "data/empirical/human_patchseq/archive/certified_hardware_exact_short_resource_evidence"
AGG_SHA = "d4186ba7dd26dd8968256c250ccfc90c113920693e27b9acba51d152b926ce04"
ARMS = [["Q", 0, 4096, False], ["A1", 63500, 67596, False], ["A2", 463500, 467596, False],
        ["A3", 863500, 867596, False], ["H", 867596, 871692, True]]
STAGES = ["fold_0", "fold_1", "fold_2", "fold_3", "waveform_32", "paired_8", "forecast_16", "forecast_32"]
MULTIPLIERS = [104, 104, 104, 104, 64, 48, 32, 64]
EXCLUDE = {"CPU_s", "wall_s", "peak_RSS_KiB"}
FULL_NATIVE_SAMPLES = 1363500
SHORT_NATIVE_SAMPLES = 4096
RATIO = FULL_NATIVE_SAMPLES / SHORT_NATIVE_SAMPLES

def digest(data):
    return hashlib.sha256(data).hexdigest()

def read_json(path):
    return json.loads(path.read_bytes())

def record_hash(data):
    return {"bytes": len(data), "sha256": digest(data)}

def json_bytes(obj):
    return (json.dumps(obj, sort_keys=True, indent=2, allow_nan=False) + "\n").encode()

def _passed_test_names(transcript):
    return re.findall(r"^(test_\w+) \(test_\w+\.\w+\.\1\) \.\.\. ok$", transcript, re.M)

def nonresource(row):
    return {k: v for k, v in row.items() if k not in EXCLUDE}

class TransportExactArchiveEvidence(unittest.TestCase):
    def setUp(self):
        self.summary = read_json(ARCHIVE / "aggregate.json")
        self.prov = self.summary["historical_provenance"]

    def assert_hash(self, path, pin):
        self.assertEqual(record_hash(path.read_bytes()),
                         {"bytes": pin["bytes"], "sha256": pin["sha256"]})

    def load_short(self, identity):
        if identity == "hardware":
            prefix, folder = "hardware_short", BASE
        else:
            prefix, folder = identity + "_short", ARCHIVE
        return tuple(read_json(folder / (prefix + "_" + name + ".json"))
                     for name in ("started", "short_resource_result", "resource_planning_estimate", "watchdog_receipt"))

    def test_exact_archive_integrity_and_prior_dependency(self):
        self.assertEqual(digest((ARCHIVE / "aggregate.json").read_bytes()), AGG_SHA)
        files = self.prov["exact_archived_files"]
        self.assertEqual(len(files), 12)
        self.assertEqual(set(files) | {"aggregate.json", ".gitattributes"},
                         {p.name for p in ARCHIVE.iterdir() if p.is_file()})
        for name, pin in files.items():
            data = (ARCHIVE / name).read_bytes()
            self.assert_hash(ARCHIVE / name, pin)
            self.assertTrue(name.endswith((".json", ".txt")))
            for marker in (b"/workspace/", b"/tmp/", b"/home/", b"libfile_", b"ccarenv_", b"Traceback"):
                self.assertNotIn(marker, data)
        attrs = (ARCHIVE / ".gitattributes").read_text().splitlines()
        self.assertEqual(attrs, [n + " -text" for n in sorted(set(files) | {"aggregate.json"})])
        for name, pin in self.prov["prior_hardware_exact_archive_files"].items():
            self.assertEqual(ROOT / pin["path"], BASE / name)
            self.assert_hash(BASE / name, pin)
        self.assertEqual(self.prov["prior_hardware_exact_archive_files"]["aggregate.json"]["sha256"],
                         "220c17a854ea525c9cff74a759424b1ab653c3118a4464ac9f8ffca264a4bdb4")
        # Immutable archive dependencies only, no live source pin.
        old = read_json(BASE / "aggregate.json")
        self.assertFalse(old["claims"]["full_admission_for_either"])

    def test_tiny_identity_counts_and_scope(self):
        start = read_json(ARCHIVE / "transport_tiny_started.json")
        result_file = ARCHIVE / "transport_tiny_tiny_result.json"
        result = read_json(result_file)
        watchdog = read_json(ARCHIVE / "transport_tiny_watchdog_receipt.json")
        txt = (ARCHIVE / "transport_tiny_worker_stdout.txt").read_text()
        old_txt = (BASE / "hardware_tiny_worker_stdout.txt").read_text()
        names = _passed_test_names(txt)
        prior = set(_passed_test_names(old_txt))
        self.assertEqual(len(prior), 32)
        self.assertEqual(len(names), len(set(names)))
        self.assertEqual(len(names), 40)
        self.assertEqual(set(names) - prior, set(self.summary["tiny"]["additional_transport_method_names"]))
        self.assertTrue(prior < set(names))
        self.assertEqual(names, self.summary["tiny"]["all_passed_method_names"])
        self.assertEqual(len(set(names) - prior), 8)
        self.assertIn("Ran 40 tests in 4.135s", txt)
        self.assertEqual(txt.splitlines()[-2], "OK")
        self.assertEqual(json.loads(txt.splitlines()[-1]), result)
        for field in ("expected_tests", "executed", "passed"):
            self.assertEqual(result[field], 40)
        for field in ("errors", "failed", "not_executed", "skipped", "holdout_response_values_read", "source_values_read"):
            self.assertEqual(result[field], 0)
        for field in ("actual_fit", "full_stress_started", "tiny_resource_stress_started"):
            self.assertIs(result[field], False)
        self.assertIs(result["no_fallback_or_rerun"], True)
        self.assertEqual(result["outcome"], "TINY_PASS_SYNTHETIC_ONLY")
        self.assertTrue(start["one_attempt_only"] and watchdog["one_attempt_consumed"] and watchdog["tiny_pass"])
        self.assertEqual(start["freeze_sha256"], watchdog["freeze_sha256"])
        self.assertEqual(watchdog["freeze_sha256"], self.prov["attempts"]["transport_tiny"]["freeze_sha256"])
        self.assertEqual(watchdog["result_sha256"], digest(result_file.read_bytes()))
        self.assertEqual(watchdog["exit_code"], 0)
        self.assertIsNone(watchdog["watchdog_reason"])
        self.assertLessEqual(max(result["CPU_s"], watchdog["wall_seconds"]), 120)
        self.assertLessEqual(max(result["peak_RSS_KiB"], watchdog["watchdog_peak_RSS_KiB"]), 131072)
        self.assertIs(self.summary["tiny"]["full_numerical_guard_executed"], False)
        self.assertEqual(self.summary["method"]["max_paths"], 8)
        self.assertEqual(self.summary["method"]["primary_chunk_cap"], 4094)
        self.assertEqual(self.summary["method"]["transport_only_resource_stage"], "waveform_32")

    def test_short_workload_receipt_integrity_and_admission(self):
        work = self.summary["fixed_short_workload"]
        self.assertEqual(work["arms"], ARMS)
        self.assertEqual(work["stages"], STAGES)
        self.assertEqual(work["stage_lane_base_multipliers"], MULTIPLIERS)
        self.assertEqual(work["fixture"]["samples"], FULL_NATIVE_SAMPLES)
        self.assertEqual(work["fixture"]["current_sha256"], "ffb76d61589eb01ac99a8492c935d20443b7cad1d6eec7435be9006e2d31bbdc")
        self.assertEqual(work["fixture"]["reference_sha256"], "bf971ee102e1939d28f39049a52acfa6a42bb5b387f6a09c01e07b0dcbb9df9c")
        self.assertEqual((work["CPU_wall_cap_s"], work["admission_bound_s"], work["memory_reserve_KiB"], work["physical_RSS_KiB"]),
                         (30, 100, 32768, 131072))
        self.assertEqual(work["expected_lane_base_updates"], len(ARMS)*sum(MULTIPLIERS)*SHORT_NATIVE_SAMPLES)
        self.assertEqual(work["full_lane_base_updates"], 850824000)
        self.assertEqual(work["total_stage_arm_count"], 40)
        self.assertEqual(work["short_native_samples"], SHORT_NATIVE_SAMPLES)
        for identity in ("transport", "hardware", "rational"):
            with self.subTest(identity=identity):
                start, result, estimate, watchdog = self.load_short(identity)
                folder = BASE if identity == "hardware" else ARCHIVE
                prefix = identity + "_short_"
                self.assertTrue(start["one_attempt_only"] and watchdog["one_attempt_consumed"])
                self.assertEqual(start["freeze_sha256"], watchdog["freeze_sha256"])
                self.assertEqual(watchdog["exit_code"], 0)
                self.assertIsNone(watchdog["watchdog_reason"])
                self.assertIsNone(watchdog["resource_estimate_error"])
                self.assertTrue(watchdog["complete_bounded_resource_probe"])
                self.assertEqual(watchdog["result_sha256"], digest((folder / (prefix+"short_resource_result.json")).read_bytes()))
                self.assertEqual(watchdog["estimate_sha256"], digest((folder / (prefix+"resource_planning_estimate.json")).read_bytes()))
                self.assertEqual(result["outcome"], "COMPLETED_FIXED_SHORT_RESOURCE_PROBE")
                self.assertEqual(result["completed_phases"], result["expected_phases"])
                self.assertEqual(result["completed_phases"], watchdog["completed_phases"])
                self.assertEqual(result["completed_phases"], 40)
                self.assertIsNone(result["error"])
                for flag in ("actual_fit","candidate_selected","full_stress_started","scientific_gate_substituted"):
                    self.assertIs(result[flag], False)
                for flag in ("H_initialization_is_artificial_resource_only", "fixed_fixture_verified", "independent_seed_prefix_per_arm", "one_attempt_consumed"):
                    self.assertIs(result[flag], True)
                self.assertEqual((result["source_values_read"], result["holdout_response_values_read"]), (0, 0))
                self.assertEqual(len(result["phases"]), 40)
                self.assertEqual(len(result["arm_slices"]), 5)
                for arm_index, (arm, begin, end, h) in enumerate(ARMS):
                    slice_rec = result["arm_slices"][arm_index]
                    self.assertEqual((slice_rec["arm"], slice_rec["start_native"], slice_rec["end_native"], slice_rec["H_nearcut_resource_only"]), (arm, begin, end, h))
                    for i, (stage, multiplier) in enumerate(zip(STAGES,MULTIPLIERS)):
                        row = result["phases"][arm_index*8+i]
                        self.assertEqual((row["arm"], row["stage"], row["stage_index"], row["H_nearcut_resource_only"]), (arm,stage,i,h))
                        self.assertIs(row["complete"], True)
                        self.assertEqual(row["short_native_samples"],4096)
                        self.assertEqual(row["lane_base_updates"],4096*multiplier)
                self.assertEqual(sum(p["lane_base_updates"] for p in result["phases"]),12779520)
                self.assertLessEqual(max(result["CPU_s"], watchdog["wall_seconds"]),30)
                self.assertLessEqual(max(result["peak_RSS_KiB"],watchdog["watchdog_peak_RSS_KiB"]),131072)
                self.assertEqual(estimate["ratio_full_over_arm"],RATIO)
                self.assertEqual(estimate["fixed_full_native_samples"],FULL_NATIVE_SAMPLES)
                for dimension, total, estimate_key, outside_key in (("CPU_s",result["CPU_s"],"CPU","CPU"),("wall_s",watchdog["wall_seconds"],"wall","wall")):
                    maxima = [max(r[dimension] for r in result["phases"] if r["stage"]==stage) for stage in STAGES]
                    for row, stage, mx in zip(estimate["stage_maxima"],STAGES,maxima):
                        self.assertEqual(row["stage"],stage)
                        self.assertEqual(row["max_arm_"+dimension],mx)
                    outside = total - sum(r[dimension] for r in result["phases"])
                    scaled = RATIO * sum(maxima)
                    bound = 2*(scaled+outside)+5
                    self.assertAlmostEqual(estimate["outside_"+outside_key+"_s"],outside,places=9)
                    self.assertAlmostEqual(estimate["scaled_stage_"+estimate_key+"_estimate_s"],scaled,places=9)
                    self.assertAlmostEqual(estimate["conservative_"+estimate_key+"_planning_bound_s"],bound,places=9)
                    self.assertGreater(bound,100)
                self.assertEqual(estimate["physical_RSS_KiB_with_reserve"],watchdog["watchdog_peak_RSS_KiB"]+32768)
                self.assertLessEqual(estimate["physical_RSS_KiB_with_reserve"],131072)
                self.assertEqual(set(estimate["failure_reasons"]),{"wall planning bound exceeds 100s","CPU planning bound exceeds 100s"})
                for x in (estimate,watchdog):
                    self.assertIs(x["admit_to_separate_full_review"],False)
                    self.assertIs(x["full_stress_authorized"],False)

    def test_phase_byte_digest_reconstruction_and_precise_aggregate_parity(self):
        for tag in ("transport_short","rational_short"):
            result = read_json(ARCHIVE/(tag+"_short_resource_result.json"))
            pins = self.prov["phase_digests"][tag]
            self.assertEqual(len(pins),40)
            for i, (row,pin) in enumerate(zip(result["phases"],pins),1):
                self.assertEqual(pin,{"ordinal":i,**record_hash(json_bytes(row))})
        tr = self.load_short("transport")[1]
        for prior in ("hardware","rational"):
            baseline = self.load_short(prior)[1]
            self.assertEqual(len(baseline["phases"]),40)
            self.assertEqual([nonresource(row) for row in tr["phases"]],
                             [nonresource(row) for row in baseline["phases"]])
            self.assertEqual(tr["arm_slices"],baseline["arm_slices"])
            self.assertEqual(self.summary["aggregate_comparison"]["trans_vs_"+prior+"_equal_nonresource_phase_rows"],40)
            self.assertEqual(self.summary["aggregate_comparison"]["trans_vs_"+prior+"_equal_arm_slice_records"],5)
        self.assertEqual(set(self.summary["aggregate_comparison"]["nonresource_fields_excluded"]),EXCLUDE)
        self.assertEqual(tr["transport_blas_guard"],{
            "core":"SkylakeX","threads":1,
            "numpy_sha256":"ba96467ae494babaf7c3458b09cc03c4200c2e10010860d80e452ffb8b01c8cd",
            "openblas_sha256":"ee2039cf13a45e1e89f04d0cea9585657d93ffaa425594e1935161013fdf4e12"})
        self.assertEqual(tr["transport_blas_guard"],self.summary["method"]["loaded_BLAS_guard"])

    def test_negative_full_gate_and_no_claims(self):
        c = self.summary["claims"]
        self.assertIs(c["no_native_execution_during_archive"],True)
        self.assertEqual(c["source_values_read"],0)
        self.assertEqual(c["holdout_response_values_read"],0)
        for flag in ("actual_fit","candidate_selected","default_changed","live_runtime_changed",
                     "biological_validation","scientific_gate_substituted","full_resource_feasibility",
                     "full_numerical_qualification","full_stress_started","full_stress_authorized",
                     "model_promotion","prior_abstentions_changed"):
            self.assertIs(c[flag],False)
        tiny = read_json(ARCHIVE/"transport_tiny_watchdog_receipt.json")
        transport = self.load_short("transport")
        hardware = self.load_short("hardware")
        rational = self.load_short("rational")
        self.assertEqual(self.prov["transport_resource_linked_tiny_freeze_sha256"], tiny["freeze_sha256"])
        self.assertEqual(self.prov["transport_resource_linked_tiny_result_sha256"], tiny["result_sha256"])
        self.assertEqual(self.prov["prior_hardware_resource_freeze_sha256"],hardware[3]["freeze_sha256"])
        for tag, short in (("transport_short",transport),("rational_short",rational)):
            self.assertEqual(self.prov["attempts"][tag]["freeze_sha256"],short[3]["freeze_sha256"])
        s = self.summary["short_observations"]
        for identity, short in (("transport",transport),("hardware",hardware),("rational",rational)):
            self.assertEqual(s[identity]["watchdog_wall_s"],short[3]["wall_seconds"])
            self.assertEqual(s[identity]["worker_CPU_s"],short[1]["CPU_s"])
            self.assertEqual(s[identity]["conservative_wall_planning_bound_s"],short[2]["conservative_wall_planning_bound_s"])
            self.assertEqual(s[identity]["conservative_CPU_planning_bound_s"],short[2]["conservative_CPU_planning_bound_s"])
            self.assertIs(s[identity]["admit_to_separate_full_review"],False)
        self.assertAlmostEqual(s["transport"]["conservative_wall_planning_bound_s"],229.16103451702887)
        self.assertAlmostEqual(s["transport"]["conservative_CPU_planning_bound_s"],220.93629915780298)
        self.assertGreater(s["transport"]["conservative_wall_planning_bound_s"],100)
        self.assertGreater(s["transport"]["conservative_CPU_planning_bound_s"],100)
        compare = self.summary["aggregate_comparison"]
        for prior, expected in (("hardware",1.0187189520952644),("rational",5.42925475211444)):
            ratio = s[prior]["watchdog_wall_s"]/s["transport"]["watchdog_wall_s"]
            self.assertAlmostEqual(ratio,expected)
            self.assertEqual(compare[prior+"_over_transport_watchdog_wall_ratio"],ratio)
        self.assertIs(compare["single_sequential_short_observations"],True)
        for flag in ("hardware_controlled_comparison","full_waveform_parity_claim","full_state_trajectory_parity_claim","full_guard_parity_claim"):
            self.assertIs(compare[flag],False)

if __name__=="__main__":
    unittest.main()
