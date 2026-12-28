"""Check inert historical synthetic receipts only, without candidate imports."""
from pathlib import Path
import hashlib
import json
import re
import unittest

ROOT = Path(__file__).resolve().parents[1]
ARCHIVE = ROOT / "data/empirical/human_patchseq/archive/packed_inline_exact_short_resource_evidence"
BASE = ROOT / "data/empirical/human_patchseq/archive/certified_hardware_exact_short_resource_evidence"
TRANSPORT = ROOT / "data/empirical/human_patchseq/archive/transport_exact_short_resource_evidence"
AGG_SHA = "d177afd7c00c8b5a6a0795009780c6302fa151205e7564cba97562c904ff800c"
ARMS = [["Q", 0, 4096, False], ["A1", 63500, 67596, False], ["A2", 463500, 467596, False],
        ["A3", 863500, 867596, False], ["H", 867596, 871692, True]]
STAGES = ["fold_0","fold_1","fold_2","fold_3","waveform_32","paired_8","forecast_16","forecast_32"]
MULT = [104,104,104,104,64,48,32,64]
EXCLUDE = {"CPU_s","wall_s","peak_RSS_KiB"}
RATIO = 1363500 / 4096

def digest(data):
    return hashlib.sha256(data).hexdigest()

def read_json(path):
    return json.loads(path.read_bytes())

def byte_pin(data):
    return {"bytes":len(data),"sha256":digest(data)}

def json_bytes(row):
    return (json.dumps(row,sort_keys=True,indent=2,allow_nan=False)+"\n").encode()

def _passed_test_names(transcript):
    return re.findall(r"^(test_\w+) \(test_\w+\.\w+\.\1\) \.\.\. ok$", transcript,re.M)

def nonresource(row):
    return {k:v for k,v in row.items() if k not in EXCLUDE}

class PackedInlineArchiveEvidence(unittest.TestCase):
    def setUp(self):
        self.a = read_json(ARCHIVE/"aggregate.json")
        self.p = self.a["historical_provenance"]

    def assert_pin(self,path,pin):
        self.assertEqual(byte_pin(path.read_bytes()),{"bytes":pin["bytes"],"sha256":pin["sha256"]})

    @staticmethod
    def load_short(key):
        base = BASE if key=="hardware" else ARCHIVE
        prefix = key+"_short_"
        return tuple(read_json(base/(prefix+n+".json")) for n in
                     ("started","short_resource_result","resource_planning_estimate","watchdog_receipt"))

    def test_exact_bytes_dependencies_and_scoped_attrs(self):
        self.assertEqual(digest((ARCHIVE/"aggregate.json").read_bytes()),AGG_SHA)
        files=self.p["exact_archived_files"]
        self.assertEqual(len(files),16)
        self.assertEqual(set(files)|{"aggregate.json",".gitattributes"},{p.name for p in ARCHIVE.iterdir() if p.is_file()})
        for name,pin in files.items():
            data=(ARCHIVE/name).read_bytes()
            self.assert_pin(ARCHIVE/name,pin)
            self.assertTrue(name.endswith((".json",".txt")))
            for marker in (b"/workspace/",b"/tmp/",b"/home/",b"libfile_",b"ccarenv_",b"Traceback"):
                self.assertNotIn(marker,data)
        self.assertEqual((ARCHIVE/".gitattributes").read_text().splitlines(),
                         [name+" -text" for name in sorted(set(files)|{"aggregate.json"})])
        for name,pin in self.p["prior_hardware_exact_archive_files"].items():
            self.assertEqual(ROOT/pin["path"], BASE/name)
            self.assert_pin(BASE/name,pin)
        self.assertEqual(digest((BASE/"aggregate.json").read_bytes()),
                         "220c17a854ea525c9cff74a759424b1ab653c3118a4464ac9f8ffca264a4bdb4")
        self.assertEqual(digest((TRANSPORT/"aggregate.json").read_bytes()),
                         "d4186ba7dd26dd8968256c250ccfc90c113920693e27b9acba51d152b926ce04")
        self.assertEqual(self.p["prior_transport_aggregate_sha256"],digest((TRANSPORT/"aggregate.json").read_bytes()))
        self.assertEqual(self.p["prior_transport_file_count_preserved"],16)
        self.assertFalse(read_json(BASE/"aggregate.json")["claims"]["full_admission_for_either"])
        self.assertFalse(read_json(TRANSPORT/"aggregate.json")["claims"]["full_resource_feasibility"])

    def test_distinct_tiny_passes_one_shot_links_and_contracts(self):
        old=set(_passed_test_names((BASE/"hardware_tiny_worker_stdout.txt").read_text()))
        self.assertEqual(len(old),32)
        table={"packed":(3.882,4.149514),"inline":(6.737,7.300723)}
        for key,(seconds,cpu) in table.items():
            with self.subTest(candidate=key):
                method=self.a["methods"][key]
                q=method["tiny"]
                prefix=key+"_tiny_"
                start=read_json(ARCHIVE/(prefix+"started.json"))
                path=ARCHIVE/(prefix+"tiny_result.json")
                result=read_json(path)
                wd=read_json(ARCHIVE/(prefix+"watchdog_receipt.json"))
                text=(ARCHIVE/(prefix+"worker_stdout.txt")).read_text()
                names=_passed_test_names(text)
                self.assertEqual(len(names),len(set(names)))
                self.assertEqual(len(names),40)
                self.assertTrue(old<set(names))
                self.assertEqual(len(set(names)-old),8)
                self.assertEqual(q["all_passed_method_names"],names)
                self.assertEqual(q["additional_method_names"],[n for n in names if n not in old])
                self.assertEqual(q["predecessor_hardware_method_names_retained"],32)
                self.assertEqual(q["unittest_elapsed_s"],seconds)
                self.assertIn(f"Ran 40 tests in {seconds:.3f}s",text)
                self.assertEqual(text.splitlines()[-2],"OK")
                self.assertEqual(json.loads(text.splitlines()[-1]),result)
                for n in ("expected_tests","executed","passed"):
                    self.assertEqual(result[n],40)
                for n in ("defined","executed","passed"):
                    self.assertEqual(q[n],40)
                for n in ("failed","errors","skipped","not_executed","source_values_read","holdout_response_values_read"):
                    self.assertEqual(result[n],0)
                for n in ("actual_fit","full_stress_started","tiny_resource_stress_started"):
                    self.assertIs(result[n],False)
                self.assertIs(q["full_numerical_guard_executed"],False)
                self.assertTrue(result["no_fallback_or_rerun"])
                self.assertEqual(result["outcome"],"TINY_PASS_SYNTHETIC_ONLY")
                self.assertTrue(start["one_attempt_only"] and wd["one_attempt_consumed"] and wd["tiny_pass"] and wd["result_exists"])
                self.assertEqual(wd["exit_code"],0)
                self.assertIsNone(wd["watchdog_reason"])
                self.assertEqual(start["freeze_sha256"],wd["freeze_sha256"])
                self.assertEqual(wd["freeze_sha256"],self.p["attempts"][key+"_tiny"]["freeze_sha256"])
                self.assertEqual(wd["result_sha256"],digest(path.read_bytes()))
                self.assertEqual(method["provenance_links"]["tiny_freeze_sha256"],wd["freeze_sha256"])
                self.assertEqual(method["provenance_links"]["tiny_result_sha256"],wd["result_sha256"])
                self.assertEqual(result["CPU_s"],cpu)
                self.assertEqual(q["worker_CPU_s"],cpu)
                self.assertEqual(q["CPU_wall_cap_s"],120)
                self.assertEqual(q["physical_RSS_cap_KiB"],131072)
                self.assertIs(q["one_CPU_thread"],True)
                self.assertLessEqual(max(result["CPU_s"],wd["wall_seconds"]),120)
                self.assertLessEqual(max(result["peak_RSS_KiB"],wd["watchdog_peak_RSS_KiB"]),131072)
                self.assertEqual(method["contract"]["original_hardware_C_prefix_sha256"],
                                 "1d8ad3bb66f83a5c2a8aa78b9acb7e50e84d221e4192b19110be55d7ee6618da")
        p=self.a["methods"]["packed"]["contract"]
        i=self.a["methods"]["inline"]["contract"]
        self.assertNotEqual(p["identity"],i["identity"])
        self.assertEqual(p["pack_width"],4)
        self.assertTrue(p["all_four_proof_success_required"])
        self.assertEqual(p["fixed_native_mode_by_lane_count"],{"1":2,"16":3,"32":3,"52":3})
        self.assertTrue(p["declared_role_mapping_not_observed_dispatch_fraction"])
        self.assertFalse(p["transport_candidate_stacked"])
        self.assertTrue(i["static_no_implicit_contraction"])
        self.assertEqual(i["new_exact_scalar_mode_for_all_roles"],3)
        self.assertFalse(i["packed_candidate_stacked"])
        self.assertFalse(i["transport_candidate_stacked"])

    def test_fixed_short_denominators_complete_and_phase_digests(self):
        work=self.a["fixed_short_workload"]
        self.assertEqual(work["arms"],ARMS)
        self.assertEqual(work["stages"],STAGES)
        self.assertEqual(work["stage_lane_base_multipliers"],MULT)
        self.assertEqual(work["fixture"],{
           "samples":1363500,
           "current_sha256":"ffb76d61589eb01ac99a8492c935d20443b7cad1d6eec7435be9006e2d31bbdc",
           "reference_sha256":"bf971ee102e1939d28f39049a52acfa6a42bb5b387f6a09c01e07b0dcbb9df9c"})
        self.assertEqual(work["short_native_samples"],4096)
        self.assertEqual(work["expected_lane_base_updates"],5*4096*sum(MULT))
        self.assertEqual(work["full_lane_base_updates"],850824000)
        self.assertEqual(work["total_stage_arm_count"],40)
        self.assertEqual((work["CPU_wall_cap_s"],work["admission_bound_s"],work["memory_reserve_KiB"],work["physical_RSS_KiB"]),(30,100,32768,131072))
        hw=self.load_short("hardware")
        for key in ("packed","inline"):
            with self.subTest(candidate=key):
                start,r,e,w=self.load_short(key)
                prefix=key+"_short_"
                self.assertEqual(start["freeze_sha256"],w["freeze_sha256"])
                self.assertEqual(w["freeze_sha256"],self.p["attempts"][key+"_short"]["freeze_sha256"])
                self.assertEqual(self.a["methods"][key]["provenance_links"]["prior_hardware_resource_freeze_sha256"],hw[3]["freeze_sha256"])
                self.assertTrue(start["one_attempt_only"] and w["one_attempt_consumed"] and w["complete_bounded_resource_probe"])
                self.assertEqual(w["exit_code"],0)
                self.assertIsNone(w["watchdog_reason"])
                self.assertIsNone(w["resource_estimate_error"])
                self.assertEqual(w["result_sha256"],digest((ARCHIVE/(prefix+"short_resource_result.json")).read_bytes()))
                self.assertEqual(w["estimate_sha256"],digest((ARCHIVE/(prefix+"resource_planning_estimate.json")).read_bytes()))
                self.assertEqual(r["outcome"],"COMPLETED_FIXED_SHORT_RESOURCE_PROBE")
                self.assertIsNone(r["error"])
                self.assertEqual(r["completed_phases"],r["expected_phases"])
                self.assertEqual(r["completed_phases"],w["completed_phases"])
                self.assertEqual(r["completed_phases"],40)
                self.assertEqual(len(r["phases"]),40)
                self.assertEqual(len(r["arm_slices"]),5)
                self.assertEqual(len(self.p["phase_digests"][key+"_short"]),40)
                for flag in ("actual_fit","candidate_selected","full_stress_started","scientific_gate_substituted"):
                    self.assertIs(r[flag],False)
                for flag in ("H_initialization_is_artificial_resource_only","fixed_fixture_verified","independent_seed_prefix_per_arm","one_attempt_consumed"):
                    self.assertIs(r[flag],True)
                self.assertEqual((r["source_values_read"],r["holdout_response_values_read"]),(0,0))
                for a,(arm,beg,end,h) in enumerate(ARMS):
                    s=r["arm_slices"][a]
                    self.assertEqual((s["arm"],s["start_native"],s["end_native"],s["H_nearcut_resource_only"]),(arm,beg,end,h))
                    for i,(stage,mult) in enumerate(zip(STAGES,MULT)):
                        idx=a*8+i
                        row=r["phases"][idx]
                        self.assertEqual((row["arm"],row["stage"],row["stage_index"],row["H_nearcut_resource_only"]),(arm,stage,i,h))
                        self.assertTrue(row["complete"])
                        self.assertEqual(row["short_native_samples"],4096)
                        self.assertEqual(row["lane_base_updates"],4096*mult)
                        self.assertEqual(self.p["phase_digests"][key+"_short"][idx],{"ordinal":idx+1,**byte_pin(json_bytes(row))})
                self.assertEqual(sum(row["lane_base_updates"] for row in r["phases"]),12779520)
                if key=="packed":
                    self.assertFalse(r["transport_candidate_stacked"])
                    self.assertEqual(r["fixed_native_mode_by_lane_count"],{"1":2,"16":3,"32":3,"52":3})

    def test_short_admission_calculation_and_exact_nonresource_parity(self):
        hw=self.load_short("hardware")
        old=hw[1]
        self.assertEqual(set(self.a["nonresource_fields_excluded"]),EXCLUDE)
        expected={"packed":(368.9949830103724,367.0957658114764,2.7659974690000126,2.671837,57136,89904),
                  "inline":(292.4457569190179,284.71422536754307,2.2916499230000227,2.161965,55704,88472)}
        for key, exp in expected.items():
            with self.subTest(candidate=key):
                _,r,e,w=self.load_short(key)
                m=self.a["methods"][key]
                self.assertEqual([nonresource(p) for p in old["phases"]],[nonresource(p) for p in r["phases"]])
                self.assertEqual(old["arm_slices"],r["arm_slices"])
                c=m["relative_to_hardware"]
                self.assertEqual((c["aligned_phase_rows"],c["equal_nonresource_phase_rows"],c["equal_artificial_arm_slice_records"]),(40,40,5))
                self.assertLessEqual(max(r["CPU_s"],w["wall_seconds"]),30)
                self.assertLessEqual(max(r["peak_RSS_KiB"],w["watchdog_peak_RSS_KiB"]),131072)
                self.assertEqual(e["ratio_full_over_arm"],RATIO)
                self.assertEqual(e["fixed_full_native_samples"],1363500)
                self.assertEqual(len(e["stage_maxima"]),8)
                for dimension,total,tag in (("CPU_s",r["CPU_s"],"CPU"),("wall_s",w["wall_seconds"],"wall")):
                    maxima=[max(p[dimension] for p in r["phases"] if p["stage"]==stage) for stage in STAGES]
                    for row,stage,mx in zip(e["stage_maxima"],STAGES,maxima):
                        self.assertEqual(row["stage"],stage)
                        self.assertEqual(row["max_arm_"+dimension],mx)
                    outside=total-sum(p[dimension] for p in r["phases"])
                    scaled=RATIO*sum(maxima)
                    bound=2*(scaled+outside)+5
                    self.assertAlmostEqual(e["outside_"+tag+"_s"],outside,places=9)
                    self.assertAlmostEqual(e["scaled_stage_"+tag+"_estimate_s"],scaled,places=9)
                    self.assertAlmostEqual(e["conservative_"+tag+"_planning_bound_s"],bound,places=9)
                    self.assertGreater(bound,100)
                self.assertEqual(e["physical_RSS_KiB_with_reserve"],w["watchdog_peak_RSS_KiB"]+32768)
                self.assertLessEqual(e["physical_RSS_KiB_with_reserve"],131072)
                self.assertEqual(set(e["failure_reasons"]),{"wall planning bound exceeds 100s","CPU planning bound exceeds 100s"})
                self.assertEqual((e["conservative_wall_planning_bound_s"],e["conservative_CPU_planning_bound_s"],w["wall_seconds"],
                                  r["CPU_s"],w["watchdog_peak_RSS_KiB"],e["physical_RSS_KiB_with_reserve"]),exp)
                s=m["short"]
                self.assertEqual((s["conservative_wall_planning_bound_s"],s["conservative_CPU_planning_bound_s"],
                                  s["watchdog_wall_s"],s["worker_CPU_s"],s["watchdog_peak_RSS_KiB"],s["RSS_with_reserve_KiB"]),exp)
                for x in (e,w,s):
                    self.assertIs(x["admit_to_separate_full_review"],False)
                    self.assertIs(x["full_stress_authorized"],False)
                self.assertEqual(c["wall_ratio_candidate_over_hardware"],w["wall_seconds"]/hw[3]["wall_seconds"])
                self.assertEqual(c["CPU_ratio_candidate_over_hardware"],r["CPU_s"]/old["CPU_s"])
                self.assertGreater(c["wall_ratio_candidate_over_hardware"],1)
                self.assertGreater(c["CPU_ratio_candidate_over_hardware"],1)

    def test_no_full_default_qualification_or_controlled_speed_claims(self):
        c=self.a["claims"]
        self.assertEqual(c["source_values_read"],0)
        self.assertEqual(c["holdout_response_values_read"],0)
        self.assertTrue(c["no_native_execution_during_archive"])
        for flag in ("actual_fit","candidate_selected","model_promotion","full_stress_started","full_stress_authorized",
                     "full_resource_feasibility","full_numerical_qualification","scientific_gate_substituted",
                     "biological_validation","default_changed","live_runtime_changed","prior_abstentions_changed"):
            self.assertIs(c[flag],False)
        for k in ("packed","inline"):
            o=self.a["methods"][k]["relative_to_hardware"]
            self.assertIs(o["single_sequential_observations"],True)
            for key in ("hardware_controlled_comparison","full_waveform_parity_claim","full_state_trajectory_parity_claim","full_guard_parity_claim"):
                self.assertIs(o[key],False)

if __name__=="__main__":
    unittest.main()
