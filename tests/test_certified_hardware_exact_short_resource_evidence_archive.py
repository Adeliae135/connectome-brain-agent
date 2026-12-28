"""Check inert synthetic evidence only; never import/execute a native candidate."""
from hashlib import sha256
import json
import math
from pathlib import Path
import re
import unittest

BASE = (Path(__file__).resolve().parents[1] / "data" / "empirical" /
        "human_patchseq" / "archive" / "certified_hardware_exact_short_resource_evidence")
AGGREGATE_SHA256 = "220c17a854ea525c9cff74a759424b1ab653c3118a4464ac9f8ffca264a4bdb4"

def read(name):
    return json.loads((BASE / name).read_bytes())

def digest(name):
    return sha256((BASE / name).read_bytes()).hexdigest()

def close(x, y):
    return math.isclose(x, y, rel_tol=1e-12, abs_tol=1e-9)


class TestCertifiedHardwareExactShortResourceArchive(unittest.TestCase):
    def test_immutable_safe_receipt_bytes(self):
        self.assertEqual(digest("aggregate.json"), AGGREGATE_SHA256)
        historical = read("aggregate.json")["historical_provenance"]["exact_archived_files"]
        self.assertEqual(len(historical), 16)
        for name, facts in historical.items():
            with self.subTest(name=name):
                data = (BASE / name).read_bytes()
                self.assertEqual(len(data), facts["bytes"])
                self.assertEqual(sha256(data).hexdigest(), facts["sha256"])
                for token in (b"/workspace/", b"/home/agent/", b"/opt/codex/",
                              b"human-noise-", b"libfile_", b"Sentinel_",
                              b"Traceback (most recent call last)"):
                    self.assertNotIn(token, data)

    def test_independent_tiny_passes_and_links(self):
        a = read("aggregate.json")
        for method, n in (("certified", 24), ("hardware", 32)):
            with self.subTest(method=method):
                t = read(method+"_tiny_tiny_result.json")
                s = read(method+"_tiny_started.json")
                w = read(method+"_tiny_watchdog_receipt.json")
                meta = a["methods"][method]["tiny"]
                self.assertEqual((t["expected_tests"], t["executed"], t["passed"],
                                  t["failed"], t["errors"], t["skipped"], t["not_executed"]),
                                 (n,n,n,0,0,0,0))
                self.assertEqual((meta["defined"], meta["executed"], meta["passed"],
                                  meta["failed"], meta["errors"], meta["skipped"], meta["not_executed"]),
                                 (n,n,n,0,0,0,0))
                self.assertEqual(t["outcome"], "TINY_PASS_SYNTHETIC_ONLY")
                self.assertTrue(meta["tiny_qualification"])
                self.assertTrue(w["tiny_pass"])
                self.assertTrue(w["one_attempt_consumed"])
                self.assertTrue(s["one_attempt_only"])
                self.assertTrue(t["no_fallback_or_rerun"])
                self.assertEqual(w["exit_code"], 0)
                self.assertEqual(w["result_sha256"],digest(method+"_tiny_tiny_result.json"))
                self.assertEqual(w["freeze_sha256"],s["freeze_sha256"])
                self.assertEqual(w["freeze_sha256"],
                    a["historical_provenance"]["method_attempt_pins"][method+"_tiny"]["freeze_sha256"])
                txt=(BASE/(method+"_tiny_worker_stdout.txt")).read_text(encoding="utf8")
                names=re.findall(r"^(test_\S+) \([^\n]+\.\1\) \.\.\. ok$",txt,re.MULTILINE)
                self.assertEqual(len(names),n)
                self.assertEqual(len(set(names)),n)
                self.assertEqual(names,meta["passed_test_methods"])
                self.assertIn("\nOK\n",txt)
                self.assertNotIn("FAILED (",txt)
                self.assertEqual(meta["CPU_wall_cap_s"],120)
                self.assertEqual(meta["physical_RSS_cap_KiB"],131072)
                self.assertLessEqual(t["CPU_s"],meta["CPU_wall_cap_s"])
                self.assertLessEqual(w["wall_seconds"],meta["CPU_wall_cap_s"])
                self.assertLessEqual(w["watchdog_peak_RSS_KiB"],meta["physical_RSS_cap_KiB"])
                self.assertFalse(t["actual_fit"])
                self.assertFalse(t["full_stress_started"])
                self.assertFalse(t["tiny_resource_stress_started"])
                self.assertFalse(meta["full_numerical_guard_executed"])
                self.assertEqual(t["source_values_read"],0)
                self.assertEqual(t["holdout_response_values_read"],0)

    def test_complete_fixed_short_workloads_and_exact_linkage(self):
        a=read("aggregate.json")
        f=a["fixed_short_workload"]
        self.assertEqual(f["short_native_samples"],4096)
        self.assertEqual(len(f["arms"]),5)
        self.assertEqual(len(f["stages"]),8)
        self.assertEqual(f["total_stage_arm_count"],40)
        self.assertEqual(f["stage_lane_base_multipliers"],[104,104,104,104,64,48,32,64])
        self.assertEqual(f["expected_lane_base_updates"],12779520)
        self.assertEqual(f["expected_lane_base_updates"],
                         sum(f["stage_lane_base_multipliers"])*4096*5)
        self.assertEqual(f["full_lane_base_updates"],850824000)
        self.assertEqual(f["full_lane_base_updates"],
                         sum(f["stage_lane_base_multipliers"])*1363500)
        for method in ("certified","hardware"):
            with self.subTest(method=method):
                r=read(method+"_short_short_resource_result.json")
                s=read(method+"_short_started.json")
                w=read(method+"_short_watchdog_receipt.json")
                m=a["methods"][method]["short"]
                hist=a["historical_provenance"]["method_attempt_pins"][method+"_short"]
                self.assertEqual((r["expected_phases"],r["completed_phases"],len(r["phases"])),
                                 (40,40,40))
                self.assertEqual(w["completed_phases"],40)
                self.assertTrue(r["fixed_fixture_verified"])
                self.assertTrue(r["one_attempt_consumed"])
                self.assertTrue(s["one_attempt_only"])
                self.assertTrue(w["complete_bounded_resource_probe"])
                self.assertEqual(w["exit_code"],0)
                self.assertIsNone(w["watchdog_reason"])
                self.assertEqual(w["result_sha256"],digest(method+"_short_short_resource_result.json"))
                self.assertEqual(w["estimate_sha256"],digest(method+"_short_resource_planning_estimate.json"))
                self.assertEqual(w["freeze_sha256"],s["freeze_sha256"])
                self.assertEqual(w["freeze_sha256"],hist["freeze_sha256"])
                self.assertEqual(len(hist["historical_phase_records_sha256"]),40)
                expected_keys=[(arm[0],i,stage) for arm in f["arms"]
                               for i,stage in enumerate(f["stages"])]
                self.assertEqual([(x["arm"],x["stage_index"],x["stage"]) for x in r["phases"]],
                                 expected_keys)
                for i,(phase,expected) in enumerate(zip(r["phases"],hist["historical_phase_records_sha256"]),1):
                    self.assertTrue(phase["complete"])
                    self.assertEqual(phase["short_native_samples"],4096)
                    self.assertEqual(phase["lane_base_updates"],4096*f["stage_lane_base_multipliers"][phase["stage_index"]])
                    self.assertEqual(phase["H_nearcut_resource_only"],phase["arm"]=="H")
                    # The original stage receipt was formatted exact JSON,
                    # and its bytes are independently recoverable from the
                    # preserved aggregate, not from a rerun.
                    b=(json.dumps(phase,indent=2,sort_keys=True)+"\n").encode("utf8")
                    self.assertEqual(expected["ordinal"],i)
                    self.assertEqual(len(b),expected["bytes"])
                    self.assertEqual(sha256(b).hexdigest(),expected["sha256"])
                self.assertEqual(sum(x["lane_base_updates"] for x in r["phases"]),
                                 f["expected_lane_base_updates"])
                self.assertEqual(m["lane_base_updates"],f["expected_lane_base_updates"])
                self.assertEqual([[x["arm"],x["start_native"],x["end_native"],
                                    x["H_nearcut_resource_only"]] for x in r["arm_slices"]],
                                 f["arms"])
                self.assertTrue(r["H_initialization_is_artificial_resource_only"])
                self.assertTrue(r["independent_seed_prefix_per_arm"])
                self.assertEqual(r["scope"],"artificial short resource surrogate; no actual response, fit, scientific qualification or full stress")
                self.assertFalse(r["actual_fit"])
                self.assertEqual(r["source_values_read"],0)
                self.assertEqual(r["holdout_response_values_read"],0)
                self.assertFalse(r["candidate_selected"])
                self.assertFalse(r["scientific_gate_substituted"])
                self.assertFalse(r["full_stress_started"])
                self.assertEqual(f["CPU_wall_cap_s"],30)
                self.assertLessEqual(r["CPU_s"],f["CPU_wall_cap_s"])
                self.assertLessEqual(w["wall_seconds"],f["CPU_wall_cap_s"])
                self.assertLessEqual(w["watchdog_peak_RSS_KiB"],f["physical_RSS_KiB"])

    def test_unchanged_planning_arithmetic_and_negative_admission(self):
        a=read("aggregate.json")
        f=a["fixed_short_workload"]
        self.assertEqual(f["admission_bound_s"],100)
        self.assertEqual(f["physical_RSS_KiB"],131072)
        self.assertEqual(f["memory_reserve_KiB"],32768)
        for method in ("certified","hardware"):
            with self.subTest(method=method):
                r=read(method+"_short_short_resource_result.json")
                w=read(method+"_short_watchdog_receipt.json")
                e=read(method+"_short_resource_planning_estimate.json")
                m=a["methods"][method]["short"]
                self.assertEqual(e["fixed_full_native_samples"],1363500)
                ratio=e["fixed_full_native_samples"]/f["short_native_samples"]
                self.assertEqual(ratio,e["ratio_full_over_arm"])
                self.assertEqual(ratio,332.8857421875)
                self.assertEqual([x["stage"] for x in e["stage_maxima"]],f["stages"])
                for row in e["stage_maxima"]:
                    phases=[x for x in r["phases"] if x["stage"]==row["stage"]]
                    self.assertEqual(len(phases),5)
                    self.assertEqual(row["max_arm_CPU_s"],max(x["CPU_s"] for x in phases))
                    self.assertEqual(row["max_arm_wall_s"],max(x["wall_s"] for x in phases))
                cpu=ratio*sum(x["max_arm_CPU_s"] for x in e["stage_maxima"])
                wall=ratio*sum(x["max_arm_wall_s"] for x in e["stage_maxima"])
                cpu_out=r["CPU_s"]-sum(x["CPU_s"] for x in r["phases"])
                wall_out=w["wall_seconds"]-sum(x["wall_s"] for x in r["phases"])
                self.assertTrue(close(cpu,e["scaled_stage_CPU_estimate_s"]))
                self.assertTrue(close(wall,e["scaled_stage_wall_estimate_s"]))
                self.assertTrue(close(cpu_out,e["outside_CPU_s"]))
                self.assertTrue(close(wall_out,e["outside_wall_s"]))
                self.assertTrue(close(2*(cpu+cpu_out)+5,e["conservative_CPU_planning_bound_s"]))
                self.assertTrue(close(2*(wall+wall_out)+5,e["conservative_wall_planning_bound_s"]))
                self.assertEqual(e["physical_RSS_KiB_with_reserve"],
                                 w["watchdog_peak_RSS_KiB"]+f["memory_reserve_KiB"])
                self.assertLessEqual(e["physical_RSS_KiB_with_reserve"],f["physical_RSS_KiB"])
                self.assertGreater(e["conservative_CPU_planning_bound_s"],100)
                self.assertGreater(e["conservative_wall_planning_bound_s"],100)
                self.assertEqual(set(e["failure_reasons"]),{"wall planning bound exceeds 100s","CPU planning bound exceeds 100s"})
                for row in (e,w,m):
                    self.assertFalse(row["admit_to_separate_full_review"])
                    self.assertFalse(row["full_stress_authorized"])
                self.assertFalse(m["full_resource_feasibility"])
                self.assertFalse(m["full_numerical_qualification"])
                self.assertFalse(m["full_stress_started"])
                self.assertEqual(m["conservative_wall_planning_bound_s"],
                                 e["conservative_wall_planning_bound_s"])
                self.assertEqual(m["conservative_CPU_planning_bound_s"],
                                 e["conservative_CPU_planning_bound_s"])

    def test_narrow_phase_aggregate_equality_and_no_promotion(self):
        a=read("aggregate.json")
        x=read("certified_short_short_resource_result.json")
        y=read("hardware_short_short_resource_result.json")
        c=a["aggregate_comparison"]
        drop=set(c["nonresource_fields_excluded"])
        self.assertEqual(drop,{"CPU_s","wall_s","peak_RSS_KiB"})
        self.assertEqual(x["arm_slices"],y["arm_slices"])
        self.assertEqual(len(x["phases"]),len(y["phases"]))
        self.assertEqual(sum({k:v for k,v in p.items() if k not in drop}==
                             {k:v for k,v in q.items() if k not in drop}
                             for p,q in zip(x["phases"],y["phases"])),40)
        self.assertEqual(c["nonresource_equal_phase_rows"],40)
        self.assertEqual(c["total_aligned_phase_rows"],40)
        self.assertTrue(c["five_arm_slice_aggregates_equal"])
        self.assertTrue(c["single_sequential_short_observations"])
        self.assertFalse(c["full_waveform_parity_claim"])
        self.assertFalse(c["full_guard_parity_claim"])
        self.assertFalse(c["hardware_controlled_comparison"])
        first=a["methods"]["certified"]["short"]
        last=a["methods"]["hardware"]["short"]
        self.assertTrue(close(last["watchdog_wall_s"]/first["watchdog_wall_s"],
                              c["hardware_over_certified_watchdog_wall_ratio"]))
        self.assertTrue(close(last["worker_CPU_s"]/first["worker_CPU_s"],
                              c["hardware_over_certified_worker_CPU_ratio"]))
        self.assertTrue(close(last["conservative_wall_planning_bound_s"]/
                              first["conservative_wall_planning_bound_s"],
                              c["hardware_over_certified_planning_wall_ratio"]))
        self.assertNotEqual(a["methods"]["certified"]["method_identity"],
                            a["methods"]["hardware"]["method_identity"])
        self.assertTrue(a["method_contracts"]["shared"]["old_gates_unchanged"])
        self.assertTrue(a["method_contracts"]["certified"]["exact_rational_fallback_retained"])
        self.assertTrue(a["method_contracts"]["hardware"]["exact_rational_fallback_retained"])
        for k in ("actual_fit","candidate_selected","scientific_gate_substituted",
                  "biological_validation","model_promotion","live_runtime_changed",
                  "default_changed","full_stress_started","full_admission_for_either",
                  "full_resource_feasibility_for_either","full_numerical_qualification_for_either",
                  "prior_abstentions_changed"):
            self.assertFalse(a["claims"][k])
        self.assertEqual(a["claims"]["source_values_read"],0)
        self.assertEqual(a["claims"]["holdout_response_values_read"],0)


if __name__=="__main__":
    unittest.main()
