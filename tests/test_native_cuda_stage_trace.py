"""CPU regression tests for the trace contract; these are not GPU speed measurements."""
import json
import re
import tempfile
import unittest
from contextlib import redirect_stderr
from io import StringIO
import importlib.util
from pathlib import Path
from types import SimpleNamespace

from evaluation.native_cuda_stage_probe import Capture, _exact, main, run
from evaluation.native_cuda_stage_trace import MAX_EVENTS, STAGES, attribute, plan


def fixture(flags=(False, True), *, edges=4, budget=True):
    rows, t = [], 10
    for index, name in enumerate(plan(flags, edges=edges, budget=budget)):
        dur = index + 1
        rows.append({"cat": "kernel", "ph": "X", "name": f"void {name}(float const*, int)",
                     "args": {"device": 0, "stream": 7}, "ts": t, "dur": dur})
        t += dur + 2
    return {"traceEvents": rows}


class StageTraceTests(unittest.TestCase):
    def check(self, data, flags=(False, True), edges=4, budget=True):
        return attribute(data, flags, edges=edges, budget=budget, device=0)

    def test_real_native_dispatch_contract(self):
        spec = importlib.util.find_spec("evaluation.native_cuda_learning_chunk")
        self.assertIsNotNone(spec, "source module missing from the matched checkout")
        text = Path(spec.origin).read_text(encoding="utf-8")
        self.assertEqual(re.findall(r"\b(\w+)<<<", text), list(STAGES))
        self.assertRegex(text, r"if\(e\)\s*\{\s*update_edge<<<")
        self.assertRegex(text, r"if\(budget_enabled\s*&&\s*mode==2\)\s*\{\s*apply_budget<<<")
        self.assertTrue(all("stream" in launch for launch in re.findall(r"\w+<<<(.*?)>>>", text)))

    def test_explicit_schedule_and_coverage(self):
        expected = ["integrate_step", "emit_project", "update_edge", "advance_post_history"]
        self.assertEqual(plan([False, True], edges=2, budget=True), expected + expected + ["apply_budget"])
        self.assertEqual(plan([False], edges=0, budget=True), [STAGES[0], STAGES[1], STAGES[3]])
        self.assertNotIn("apply_budget", plan([True], edges=1, budget=False))

    def test_stage_total_gap_units_and_categorical_launches(self):
        data = fixture()
        data["traceEvents"] = list(reversed(data["traceEvents"])) + [
            {"cat":"cuda_runtime", "ph":"X", "name":"cudaLaunchKernel", "dur":2000}]
        row = self.check(data)
        self.assertEqual((row["kernel_count"],row["device_kernel_total_us"]), (9,45))
        self.assertEqual((row["inter_kernel_gap_total_us"],row["first_start_to_last_end_us"]), (16,61))
        self.assertEqual(row["stages"]["integrate_step"]["median_us"],3)
        self.assertEqual(row["stages"]["apply_budget"]["launches"],1)
        self.assertAlmostEqual(row["stages"]["emit_project"]["fraction_of_native_window"],8/61)
        empty = self.check(fixture((False,),edges=0), flags=(False,),edges=0)
        self.assertEqual(empty["stages"]["update_edge"],
                         {"launches":0,"total_us":0.0,"median_us":None,"fraction_of_native_window":0.0})

    def test_timestamps_do_not_cancel_short_durations(self):
        data = fixture()
        for x in data["traceEvents"]:
            x["ts"] = 1_000_000_000_000 + x["ts"]
            x["dur"] = x["dur"] / 10
        row = self.check(data)
        self.assertAlmostEqual(row["device_kernel_total_us"],4.5)
        self.assertAlmostEqual(row["device_kernel_total_us"] + row["inter_kernel_gap_total_us"],
                               row["first_start_to_last_end_us"])

    def test_names_require_whole_known_symbol(self):
        for s in ("not_emit_project", "foo::integrate_step", "void prefix_integrate_step()",
                  "integrate_step_wrapper(float*)", "at::kernel<integrate_step>"):
            with self.subTest(s=s):
                d = fixture()
                d["traceEvents"][0]["name"] = s
                with self.assertRaises(ValueError):
                    self.check(d)
        d = fixture()
        for x in d["traceEvents"]:
            x["name"] = x["name"][5:].split("(")[0]
        self.assertEqual(self.check(d)["kernel_count"],9)

    def test_missing_extra_reordered_budget_events_rejected(self):
        d = fixture()
        for events in ([], d["traceEvents"][:-1], d["traceEvents"] + [d["traceEvents"][-1]],
                       [d["traceEvents"][1], *d["traceEvents"][1:]]):
            with self.assertRaises(ValueError):
                self.check({"traceEvents": events})
        with self.assertRaises(ValueError):
            self.check(d, flags=(True,False))  # same count, different position!
        with self.assertRaises(ValueError):
            self.check(d, budget=False)

    def test_ambiguous_metadata_and_memcpy_rejected(self):
        for extra in ("gpu_memset", "gpu_memcpy"):
            d = fixture()
            d["traceEvents"].append({"cat":extra})
            with self.assertRaises(ValueError):
                self.check(d)
        for target, values in (("stream",(None,False,"7",-1,9)),("device",(None,"0",False,1))):
            for v in values:
                d = fixture()
                d["traceEvents"][0]["args"][target] = v
                with self.assertRaises(ValueError):
                    self.check(d)
        d = fixture()
        d["traceEvents"][0]["ph"] = "i"
        with self.assertRaises(ValueError):
            self.check(d)

    def test_overlap_and_bad_times_rejected(self):
        for field, values in (("dur",(None,False,0,-1,float("nan"),float("inf"))),
                              ("ts",(None,"7",False,-1,float("nan")))):
            for v in values:
                d = fixture()
                d["traceEvents"][0][field] = v
                with self.assertRaises(ValueError):
                    self.check(d)
        d = fixture()
        d["traceEvents"][0]["dur"] = 5
        with self.assertRaises(ValueError):
            self.check(d)

    def test_bounds_and_malformed_rows(self):
        for flags in ([],[True]*129,[0],(True,None),"True"):
            with self.assertRaises(ValueError):
                plan(flags, edges=0,budget=True)
        for edges,budget in ((-1, True),(False,True),(1,1)):
            with self.assertRaises(ValueError):
                plan([True],edges=edges,budget=budget)
        for data in (None,{},{"traceEvents":[None]},{"traceEvents":[{}]*(MAX_EVENTS+1)}):
            with self.assertRaises(ValueError):
                self.check(data)

    def test_probe_wraps_its_target_once_and_removes_raw_trace(self):
        trace = fixture()
        class Prof:
            def __enter__(self): return self
            def __exit__(self, *_): pass
            def export_chrome_trace(self,target): Path(target).write_text(json.dumps(trace))
        torch = SimpleNamespace(cuda=SimpleNamespace(synchronize=lambda _:None),
                                profiler=SimpleNamespace(profile=lambda **_:Prof(),
                                ProfilerActivity=SimpleNamespace(CPU="cpu",CUDA="cuda")))
        calls = []
        mod = SimpleNamespace(native_learning_chunk=lambda *args: calls.append(args) or 42)
        with tempfile.TemporaryDirectory() as tmp:
            def make():
                return Capture(mod,torch,SimpleNamespace(index=0),[False,True],4,True,Path(tmp))
            c=make()
            self.assertEqual(c.native_learning_chunk(9,10),42)
            self.assertEqual(calls,[(9,10)])
            self.assertEqual(c.row["kernel_count"],9)
            with self.assertRaises(RuntimeError):
                c.native_learning_chunk()
            self.assertFalse(c.path.exists())
            trace["traceEvents"]=[]
            c=make()
            with self.assertRaises(ValueError):
                c.native_learning_chunk(1)
            self.assertFalse(c.path.exists())

    def test_existing_output_refused_and_size_is_bounded(self):
        # Both guards must apply without importing torch or initializing a GPU.
        with tempfile.TemporaryDirectory() as tmp:
            target = Path(tmp) / "existing.json"
            target.write_text("unchanged")
            with redirect_stderr(StringIO()), self.assertRaises(SystemExit):
                main(["--output", str(target)])
            self.assertEqual(target.read_text(), "unchanged")
        for size in (True, 32, 4097, 65537):
            with self.assertRaises(ValueError):
                run(size)

    @unittest.skipUnless(importlib.util.find_spec("torch"), "requires optional CPU torch")
    def test_tensor_byte_gate_including_signed_zero(self):
        import torch
        x = torch.tensor([0.0, 2.0])
        _exact(x, x.clone(), torch)
        for y in (torch.tensor([-0.0, 2.0]), x.to(torch.float64), x.reshape(2,1), torch.tensor([1.0, 2.0])):
            with self.assertRaises(AssertionError):
                _exact(x, y, torch)

    def test_checkpoint_non_tensor_types_and_signed_zero_matter(self):
        torch = SimpleNamespace(is_tensor=lambda _:False)
        _exact({"state":[True,3,-0.0]}, {"state":[True,3,-0.0]},torch)
        for a,b in ((0.,-0.),(False,0),([1],(1,)),({"state":1},{"else":1})):
            with self.assertRaises(AssertionError):
                _exact(a,b,torch)


if __name__ == "__main__":
    unittest.main()
