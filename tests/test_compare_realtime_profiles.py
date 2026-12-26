"""Profile comparison rejects invalid or incomparable evidence."""
from copy import deepcopy
import unittest

from evaluation.compare_realtime_profiles import compare


def profile():
    rows=[]
    for n in (4096,65536):
        for mode in ("fixed","pair","reward","competitive"):
            for chunk in (1,4,8,16):
                r=dict(neurons=n,edges=n*16,mode=mode,chunk=chunk,activity={"spikes":10},
                    parity={"full_trace_and_final_checkpoint":"passed","spike_mismatches":0,
                            "restored_continuation":"passed" if chunk<16 else "not_applicable_single_chunk"},
                    realtime={"steps_per_second":10.0})
                if chunk==8:
                    r["instrumentation"]={"operator_profile":{"status":"measured_host_only",
                        "selected_operators":{"aten::item":{"calls":100}}}}
                rows.append(r)
    return {"config":{"dt_ms":.2},"environment":{"device_type":"cpu","pytorch":"test","machine":"test","torch_num_threads":2},"results":rows}


class ComparisonTests(unittest.TestCase):
    def setUp(self):
        self.base=profile()
        self.candidate=deepcopy(self.base)
        for r in self.candidate["results"]:
            r["realtime"]["steps_per_second"]=15.
            if "instrumentation" in r:
                r["instrumentation"]["operator_profile"]["selected_operators"]["aten::item"]["calls"]=75

    def test_matched_rows(self):
        rows=compare(self.base,self.candidate)
        self.assertEqual(len(rows),32)
        self.assertTrue(all(r["speedup"]==1.5 for r in rows))
        self.assertEqual(sum("candidate_scalar_reads" in r for r in rows),8)

    def test_reject_config_activity_parity_and_no_scalar_reduction(self):
        for mutation in ("config","activity","parity","scalar"):
            with self.subTest(mutation=mutation):
                b=deepcopy(self.candidate)
                if mutation=="config":
                    b["config"]["dt_ms"]=.1
                elif mutation=="activity":
                    b["results"][0]["activity"]["spikes"]=11
                elif mutation=="parity":
                    b["results"][0]["parity"]["spike_mismatches"]=1
                else:
                    b["results"][2]["instrumentation"]["operator_profile"]["selected_operators"]["aten::item"]["calls"]=100
                with self.assertRaises(ValueError):
                    compare(self.base,b)


    def test_explicit_learning_only_reduction_still_rejects_fixed_regression(self):
        for r in self.candidate["results"]:
            if r["mode"]=="fixed" and "instrumentation" in r:
                r["instrumentation"]["operator_profile"]["selected_operators"]["aten::item"]["calls"]=100
        rows=compare(self.base,self.candidate,reduction_modes=("pair","reward","competitive"))
        self.assertEqual(sum(r.get("scalar_read_requirement")=="nonincrease" for r in rows),2)
        with self.assertRaises(ValueError):
            compare(self.base,self.candidate)  # default strict requirement retained
        fixed=self.candidate["results"][2]
        fixed["instrumentation"]["operator_profile"]["selected_operators"]["aten::item"]["calls"]=101
        with self.assertRaisesRegex(ValueError,"regression"):
            compare(self.base,self.candidate,reduction_modes=("pair","reward","competitive"))
        fixed["instrumentation"]["operator_profile"]["selected_operators"]["aten::item"]["calls"]=100
        pair=next(r for r in self.candidate["results"] if r["mode"]=="pair" and r["chunk"]==8)
        pair["instrumentation"]["operator_profile"]["selected_operators"]["aten::item"]["calls"]=100
        with self.assertRaisesRegex(ValueError,"reduction not demonstrated"):
            compare(self.base,self.candidate,reduction_modes=("pair","reward","competitive"))


    def test_exact_relocation_requires_measured_equality_not_faster_timings(self):
        candidate = deepcopy(self.base)
        rows = compare(self.base, candidate, exact_scalar_reads=True)
        self.assertEqual(sum(r.get("scalar_read_requirement") == "exact_equality" for r in rows), 8)
        with self.assertRaisesRegex(ValueError, "reduction not demonstrated"):
            compare(self.base, candidate)  # normal performance gate remains strict
        row = candidate["results"][2]
        row["instrumentation"]["operator_profile"]["selected_operators"]["aten::item"]["calls"] = 99
        with self.assertRaisesRegex(ValueError, "scalar read count changed"):
            compare(self.base, candidate, exact_scalar_reads=True)
        row["instrumentation"]["operator_profile"]["selected_operators"]["aten::item"]["calls"] = 101
        with self.assertRaisesRegex(ValueError, "scalar read count changed"):
            compare(self.base, candidate, exact_scalar_reads=True)
        row["instrumentation"]["operator_profile"]["status"] = "unavailable"
        with self.assertRaisesRegex(ValueError, "scalar read equality not measured"):
            compare(self.base, candidate, exact_scalar_reads=True)
        candidate = deepcopy(self.base)
        candidate["results"][0]["parity"]["spike_mismatches"] = 1
        with self.assertRaisesRegex(ValueError, "reference parity failed"):
            compare(self.base, candidate, exact_scalar_reads=True)


if __name__ == "__main__":
    unittest.main()
