"""Pure local source/plan/report guard tests. No actual Torch/Metal run."""
from __future__ import annotations
import ast
import json
import os
from pathlib import Path
import types
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from evaluation import metal_deferred_4k_qualification_plan as p
from evaluation import native_metal_deferred_4k_qualification as runner

ROOT=Path(__file__).resolve().parents[1]
PINNED=Path(os.environ.get("ADE_DEFERRED_4K_PINNED_ROOT",ROOT)).resolve()


def original_plan(n):
    """Extract only pinned pure original preflight calculations; no probe."""
    values={"GIB":1024**3,"MIB":1024**2,"STATE_LIMIT":10_000_000,"STEPS":512,"CHUNK":256,"TILE":64}
    for file,name in (("evaluation/native_metal_combined_scale.py","planning"),
                      ("evaluation/native_metal_tiled_horizon.py","planning_tiled"),
                      ("evaluation/native_metal_contiguous_budget_benchmark.py","planning_contiguous_budget")):
        tree=ast.parse((PINNED/file).read_text())
        node=next(x for x in tree.body if isinstance(x,ast.FunctionDef) and x.name==name)
        exec(compile(ast.Module(body=[node],type_ignores=[]),file,"exec"),values)
    return values["planning_contiguous_budget"](n)


def mock_receipt(case):
    """Artificial arithmetic/shape fixture only, never evidence."""
    q=p.dispatch_plan(case)
    receipt={"steps":q["steps"],"expected_original":q["original"],"original_calls_observed":q["original"],
             "submitted_calls":q["acknowledged"],"deferred_emissions":q["deferred"],"fused_integrations":q["deferred"],
             "complete_submission":True,"attempted_native_calls":q["acknowledged"],"unknown_native_calls":0,
             "poisoned":False,"public_validation_passed":True}
    return {"case":case,"plan":q,"baseline_native_dispatches":q["original"],
            "candidate_native_dispatches":q["acknowledged"],"baseline_native_steps_delta":q["steps"],
            "candidate_native_steps_delta":q["steps"],"baseline_native_chunks_delta":1,"candidate_native_chunks_delta":1,
            "candidate_receipt":receipt,"mps_synchronized":True,"native_outputs_checkpoint_exact":True,
            "compared_spike_positions":q["spike_positions"],"compared_analog_positions":q["analog_positions"],
            "inputs_exact":True,"input_checkpoint_unchanged":True,"drive_sha256":"a"*64,"reward_sha256":"b"*64}


class Deferred4KPlan(unittest.TestCase):
    def test_exact_source_and_original_admission(self):
        p.verify_sources(PINNED)
        self.assertEqual(len(p.SOURCE_BLOBS),53)
        base=original_plan(p.N)
        self.assertEqual(base["required_bytes"],3355443200)
        self.assertEqual(base["native_state_elements"],217088)
        self.assertEqual(base["native_state_limit"],10_000_000)
        insufficient=dict(base,host_available_bytes=p.ORIGINAL_REQUIRED,mps_recommended_bytes=10*1024**3,
                          mps_driver_allocated_bytes=0,allowed=True)
        x=p.adapter.tighten_admission(insufficient)
        self.assertEqual(x["required_bytes"],3356491776)
        self.assertFalse(p.check_preflight(x))
        enough=dict(insufficient,host_available_bytes=p.REQUIRED)
        self.assertTrue(p.check_preflight(p.adapter.tighten_admission(enough)))
        old_refusal=dict(insufficient,host_available_bytes=p.ORIGINAL_REQUIRED-1,allowed=False)
        self.assertFalse(p.check_preflight(p.adapter.tighten_admission(old_refusal)))
        wrong=dict(x,required_bytes=p.ORIGINAL_REQUIRED)
        with self.assertRaisesRegex(RuntimeError,"reserve/gate changed"):p.check_preflight(wrong)

    def test_fixed_4k_case_counts_and_poison_gate_math(self):
        expected={"main_0":(201,146,55),"main_1":(201,146,55),"main_restored_replay":(201,146,55),
                  "late_final_zero":(28,24,4),"late_final_reward":(28,23,5),"threshold":(4,4,0)}
        for c,(old,new,skip) in expected.items():
            q=p.dispatch_plan(c);self.assertEqual((q["original"],q["acknowledged"],q["deferred"]),(old,new,skip))
            self.assertLessEqual(q["steps"],256)
            r=mock_receipt(c);self.assertTrue(p.check_submission(r,c))
            for k,v in (("unknown_native_calls",1),("poisoned",True),("public_validation_passed",False),
                        ("complete_submission",False),("fused_integrations",skip+1),("submitted_calls",new+1)):
                bad=mock_receipt(c);bad["candidate_receipt"][k]=v
                with self.assertRaisesRegex(RuntimeError,"candidate exact"):p.check_submission(bad,c)
            for k in ("mps_synchronized","native_outputs_checkpoint_exact"):
                bad=mock_receipt(c);bad[k]=False
                with self.assertRaisesRegex(RuntimeError,"synchronization or exact"):p.check_submission(bad,c)
        self.assertEqual(sum(p.dispatch_plan(c)["deferred"] for c in p.CASES),174)
        self.assertEqual(p.dispatch_plan("late_final_zero")["final_mode"],1)
        self.assertEqual(p.dispatch_plan("late_final_reward")["final_mode"],2)
        with self.assertRaises(ValueError):p.expected_reward("65k")

    def test_incomplete_or_nonactual_never_qualifies(self):
        for status in ("in_progress","blocked_memory","failed_no_qualification","complete"):
            with self.assertRaisesRegex(RuntimeError,"not complete"):p.validate_complete({"status":status})
        with self.assertRaisesRegex(RuntimeError,"actual-only"):
            p.validate_complete({"schema":"native_metal_deferred_4k_qualification_v1","status":"complete_4k_correctness_only",
                                 "actual_mps":False,"performance_measured":False,"qualified_65k":False,"default_promoted":False})

    def test_complete_schema_shape_and_corruption_fixture_only(self):
        # Artificial *in-memory* schema exercise, not an actual MPS
        # observation. Never persisted or claimed as device evidence.
        import copy
        base=original_plan(p.N)
        base.update(host_available_bytes=p.REQUIRED,mps_recommended_bytes=10*1024**3,
                    mps_driver_allocated_bytes=0,allowed=True)
        admit=p.adapter.tighten_admission(base)
        rows={c:mock_receipt(c) for c in p.CASES}
        for c in ("main_0","main_1","late_final_zero","late_final_reward"):
            row=rows[c];row.update(reference_spike_mismatches=0,reference_checkpoint_parity=True,
                independent_reference_tiles=row["plan"]["steps"]//(32 if c.startswith("main") else 4),
                reference_errors={side:dict.fromkeys(p.FIELDS,0.) for side in ("baseline","candidate")})
        rows["main_0"].update(late_pending_e=1,late_pending_i=1)
        rows["late_final_zero"].update(last_step_spikes=1,late_pending_e=1,late_pending_i=1)
        rows["late_final_reward"].update(first_four_e_current_nonzero=1,first_four_i_current_nonzero=1)
        rows["main_restored_replay"]["restored_vs_live_bitwise"]=True
        c="a"*40;t="b"*40;clean={"commit":c,"tree":t,"status_porcelain":"","reviewed_adapter_ancestor":True,"reviewed_main_merge_ancestor":True}
        r={"schema":"native_metal_deferred_4k_qualification_v1","status":"complete_4k_correctness_only",
           "actual_mps":True,"performance_measured":False,"qualified_65k":False,"default_promoted":False,
           "condition":{"neurons":4096,"edges":65536,"steps":128,"chunk":64,"reference_tile":32,
                        "late_chunk":8,"late_reference_tile":4,"learning":"competitive","batch":1,"dtype":"float32"},
           "environment":{"device":"mps","mps_available":True,"fast_math":"0","fallback":"0",
                          "torch":"ARTIFICIAL_SCHEMA_TEST","platform":"ARTIFICIAL_SCHEMA_TEST"},
           "checkout_before":clean,"checkout_after":dict(clean),"expected_checkout":{"commit":c,"tree":t},
           "reviewed_adapter_commit":p.REVIEWED_ADAPTER_COMMIT,"reviewed_main_merge":p.REVIEWED_MAIN_MERGE,
           "source_blobs":p.SOURCE_BLOBS,"runner_sha256":"a"*64,"plan_sha256":"b"*64,"config_fingerprint":"c"*64,
           "shader_sha256":{"base":p.APPROVED_BASE_SHADER_SHA256[p.N],"deferred":p.APPROVED_DEFERRED_SHADER_SHA256[p.N]},
           **dict.fromkeys(("preflight_initial","candidate_construction_preflight","fault_preflight","fault_construction_preflight"),admit),
           "cases":rows,"signed_zero_initial_pending_positions":1,"changed_exc_edges":1,"inhibitory_weight_changes":0,
           "disk_restore":{k:{"logical_step":64,"payload_bytes":1,"payload_sha256":"d"*64,"verified":True,
                               "decoded_sections_bitwise":True} for k in ("baseline","candidate")},
           "threshold":{k:{"spikes":1820,"spike_mismatches":0,"max_abs_voltage_error":0,"checkpoint":"passed"}
                        for k in ("baseline","candidate")},
           "fault":{"fresh_sacrificial_instance":True,"native_guard":True,"private_layout_rejected_before_learning_dispatch":True,
                    "poisoned":True,"retry_refused_without_dispatch":True,"candidate_initial_counts":[0,0],"candidate_final_counts":[0,0],
                    "receipt":{"steps":1,"expected_original":4,"original_calls_observed":0,"submitted_calls":0,
                               "deferred_emissions":0,"fused_integrations":0,"complete_submission":False,"attempted_native_calls":0,
                               "unknown_native_calls":0,"poisoned":True,"public_validation_passed":False}},
           "actual_fused_calls":174}
        self.assertTrue(p.validate_complete(r))  # structural gate only
        changes=(
            (lambda q:q.update(actual_mps=False),"actual-only"),
            (lambda q:q["checkout_after"].update(status_porcelain="?? dirty"),"checkout"),
            (lambda q:q["cases"]["main_1"]["candidate_receipt"].update(unknown_native_calls=1),"candidate exact"),
            (lambda q:q["cases"]["main_restored_replay"].update(compared_spike_positions=0),"trace/input"),
            (lambda q:q["cases"]["late_final_zero"].update(late_pending_i=0),"late E/I"),
            (lambda q:q["disk_restore"]["candidate"].update(verified=False),"disk restore"),
            (lambda q:q["threshold"]["candidate"].update(spike_mismatches=1),"threshold"),
            (lambda q:q["fault"]["receipt"].update(poisoned=False),"fault receipt"),
            (lambda q:q.update(actual_fused_calls=0),"fused execution"),
        )
        for mutate,match in changes:
            q=copy.deepcopy(r);mutate(q)
            with self.subTest(match=match),self.assertRaisesRegex(RuntimeError,match):p.validate_complete(q)

    def test_checkout_expected_and_clean_ancestry(self):
        c="a"*40;t="b"*40
        def fake(args,**kwargs):
            if args==["git","rev-parse","HEAD"]:return types.SimpleNamespace(stdout=c+"\n")
            if args==["git","rev-parse","HEAD^{tree}"]:return types.SimpleNamespace(stdout=t+"\n")
            if args==p.STATUS_ARGS:return types.SimpleNamespace(stdout="")
            if args in (["git","merge-base","--is-ancestor",p.REVIEWED_ADAPTER_COMMIT,c],
                        ["git","merge-base","--is-ancestor",p.REVIEWED_MAIN_MERGE,c]):
                return types.SimpleNamespace(stdout="")
            raise AssertionError(args)
        with patch.object(p.subprocess,"run",side_effect=fake) as m:
            self.assertEqual(p.checkout(ROOT,c,t),{"commit":c,"tree":t,"status_porcelain":"","reviewed_adapter_ancestor":True,"reviewed_main_merge_ancestor":True})
            self.assertEqual(m.call_count,5)
        def dirty(args,**kwargs):
            if args==p.STATUS_ARGS:return types.SimpleNamespace(stdout="?? modified.py\n")
            return fake(args,**kwargs)
        with patch.object(p.subprocess,"run",side_effect=dirty):
            with self.assertRaisesRegex(RuntimeError,"clean status differs"):p.checkout(ROOT,c,t)
        with self.assertRaisesRegex(RuntimeError,"expected exact checkout"):p.checkout(ROOT,"main",t)

    def test_runner_external_output_and_explicit_environment(self):
        with TemporaryDirectory() as d:
            root=Path(d)/"repo";root.mkdir();external=Path(d)/"outside.json"
            self.assertEqual(runner._fresh_external_output(external,root),external.resolve())
            with self.assertRaisesRegex(RuntimeError,"outside"):runner._fresh_external_output(root/"x.json",root)
            # Portable unresolved root and output aliases; no symlink privilege required.
            root_alias=root/".."/root.name
            self.assertEqual(runner._fresh_external_output(external,root_alias),external.resolve())
            for inside in (root,root/"x.json",root_alias/"x.json"):
                with self.assertRaisesRegex(RuntimeError,"outside"):
                    runner._fresh_external_output(inside,root_alias)
            with self.assertRaisesRegex(RuntimeError,"existing directory"):
                runner._fresh_external_output(external,root/"missing")
            not_a_directory=root/"file";not_a_directory.write_text("not a directory")
            with self.assertRaisesRegex(RuntimeError,"existing directory"):
                runner._fresh_external_output(external,not_a_directory)
            alias=Path(d)/"repo-alias"
            try:
                alias.symlink_to(root,target_is_directory=True)
            except (OSError,NotImplementedError):
                pass  # The unresolved aliases above exercise canonicalization everywhere.
            else:
                self.assertEqual(runner._fresh_external_output(external,alias),external.resolve())
                for inside,checkout in ((root/"x.json",alias),(alias/"x.json",root),(alias,root)):
                    with self.assertRaisesRegex(RuntimeError,"outside"):
                        runner._fresh_external_output(inside,checkout)
            external.with_name(external.name+".partial").write_text("do not replace")
            with self.assertRaisesRegex(RuntimeError,"fresh external"):runner._fresh_external_output(external,root)
            self.assertEqual(external.with_name(external.name+".partial").read_text(),"do not replace")
        with patch.dict(os.environ,{"PYTORCH_MPS_FAST_MATH":"0","PYTORCH_ENABLE_MPS_FALLBACK":"0","PYTHONDONTWRITEBYTECODE":"1"},clear=True):
            runner._explicit_environment()
        with patch.dict(os.environ,{"PYTORCH_MPS_FAST_MATH":"1","PYTORCH_ENABLE_MPS_FALLBACK":"0","PYTHONDONTWRITEBYTECODE":"1"},clear=True):
            with self.assertRaisesRegex(RuntimeError,"explicit precise"):runner._explicit_environment()

    def test_blocked_mock_runner_stops_before_graph(self):
        # No actual runner backend, Torch or MPS call. Mock refusal path
        # in isolated temp directory; never persist a complete actual report.
        c="a"*40;t="b"*40;clean={"commit":c,"tree":t,"status_porcelain":"","reviewed_adapter_ancestor":True,"reviewed_main_merge_ancestor":True}
        class Blocked:
            def __init__(self,r,output):self.report=r
            def admission(self,label):raise runner._BlockedMemory(label)
            def make_circuit(self):raise AssertionError("blocked memory tried graph allocation")
        with TemporaryDirectory() as d, patch.object(runner,"_Actual",Blocked),patch.object(runner.p,"verify_sources"),              patch.object(runner.p,"checkout",return_value=clean),patch.object(runner,"_explicit_environment"):
            output=Path(d)/"blocked_mock.json"
            self.assertEqual(runner.run(output,c,t),2)
            r=json.loads(output.read_text())
            self.assertEqual(r["status"],"blocked_memory");self.assertEqual(r["blocked_stage"],"preflight_initial")
            self.assertFalse(r["actual_mps"]);self.assertFalse(r["performance_measured"]);self.assertFalse(r["qualified_65k"])
            with self.assertRaises(RuntimeError):p.validate_complete(r)

    def test_static_runner_uses_existing_reference_and_no_timing_or_gpu_on_import(self):
        f=ROOT/"evaluation/native_metal_deferred_4k_qualification.py";tree=ast.parse(f.read_text())
        self.assertFalse(any(isinstance(n,ast.Import) and any(v.name=="torch" for v in n.names) for n in tree.body))
        text=f.read_text()
        self.assertNotIn("perf_counter",text);self.assertNotIn("time.sleep",text)
        self.assertNotIn("--neurons",text)
        self.assertIn("BrainStateManager",text);self.assertIn("simulate_heterogeneous_circuit",text)
        self.assertIn("self.t.mps.synchronize()",text);self.assertIn("private_layout_rejected_before_learning_dispatch",text)
        self.assertIn("actual.live_candidate._deferred_adapter.poison()",text)


if __name__=="__main__":unittest.main()
