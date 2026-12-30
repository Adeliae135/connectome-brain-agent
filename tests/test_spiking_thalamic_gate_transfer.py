"""Frozen metadata and invented accounting/serialization stubs only.

No Torch model creation, numerical solver, held prediction, or timing run.
Normal evaluation package import may eagerly import Torch; an isolated
source-file harness can exercise these fixtures without that package init.
"""
import dataclasses
from itertools import permutations
from types import SimpleNamespace
from unittest import TestCase, main
from unittest.mock import patch

from evaluation import spiking_thalamic_gate_transfer_cases as c
from evaluation import spiking_thalamic_gate_transfer as r
from evaluation import spiking_thalamic_gate_transfer_provenance as p


class FrozenTransferFixtures(TestCase):
    def test_metadata_exact_and_separate(self):
        inputs,targets=c.generate()
        md=r.metadata()
        self.assertEqual(md["inputs_sha256"],"cb43fef5966b615c3a8b9e64909ac0a8a5a8a44b09aac230389bbfa639450819")
        self.assertEqual(md["targets_sha256"],"6190b3413278267cac39bb9b90336fe03ba20fd8aa4b30d17634c46bd7838e43")
        self.assertFalse(md["actual_transfer_executed"])
        self.assertFalse(md["release_enabled"])
        self.assertEqual(c.verify_cases(inputs,targets),md["families"])
        self.assertEqual(len(inputs),len(targets))
        self.assertEqual((len(inputs),len({i.episode for i in inputs})),(240,30))
        self.assertEqual(sum(len(i.packets) for i in inputs),672)
        self.assertEqual(sum(x.category=="SUPPORTED" for x in targets),180)
        self.assertEqual(sum(x.category=="UNAVAILABLE_TARGET" for x in targets),12)
        self.assertEqual(sum(x.category=="AMBIGUOUS" for x in targets),48)
        self.assertEqual(sum(not i.packets for i in inputs),6)
        self.assertTrue({"label","true_channel","category","challenge"}.isdisjoint(
            {f.name for f in dataclasses.fields(c.InputTick)}|{f.name for f in dataclasses.fields(c.Packet)}))
        self.assertFalse(any(p.encoder_id.startswith("human") for i in inputs for p in i.packets))

    def test_control_cases_independently_counted(self):
        inputs,targets=c.generate()
        ii={(x.episode,x.tick):x for x in inputs};tt={(x.episode,x.tick):x for x in targets}
        for j,(a,b,d) in enumerate(permutations(range(3))):
            for t in range(8):
                y=1 if (j+t)%2==0 else -1
                for family in ("stable","glitch","switch","absence"):
                    key=(f"{family}:{j}",t);tick=ii[key];target=tt[key]
                    actual=b if family=="switch" and t>=4 else a
                    self.assertEqual((target.label,target.true_channel),(y,actual))
                    valid=set(range(3)) if family!="absence" else set(
                        ((a,b,d),(a,b,d),(b,d),(),(a,b),(a,d),(a,b,d),(a,))[t])
                    self.assertEqual({p.channel for p in tick.packets},valid)
                    for p in tick.packets:
                        perceived=b if family=="glitch" and t==3 else actual
                        self.assertEqual(p.vector,(float(y if p.channel==actual else -y),
                                                   2. if p.channel==perceived else -2.))
                        self.assertEqual((p.sequence,p.timestamp_ns),(t,(t+1)*4_000_000))
        for k in range(3):
            for t in range(8):
                a,b=(f"ambiguity:{2*k}",t),(f"ambiguity:{2*k+1}",t)
                self.assertEqual([(p.channel,p.vector) for p in ii[a].packets],
                                 [(p.channel,p.vector) for p in ii[b].packets])
                self.assertEqual(tt[a].label,-tt[b].label)
                self.assertTrue(tt[a].true_channel is None and tt[b].true_channel is None)

    def test_cursor_rejects_stale_and_wrong_session(self):
        inputs,_=c.generate()
        rows=c.episode_inputs(inputs,"absence:0")
        state=c.initial_cursor(rows,"SPIKE-STATEFUL")
        with self.assertRaises(ValueError):c.next_cursor(state,rows,rows[1])
        state=c.next_cursor(state,rows,rows[0])
        with self.assertRaises(ValueError):c.next_cursor(state,rows,rows[0])
        p=dataclasses.replace(rows[1].packets[0],sequence=0)
        tampered=dataclasses.replace(rows[1],packets=(p,)+rows[1].packets[1:])
        with self.assertRaises(ValueError):c.next_cursor(state,rows,tampered)
        with self.assertRaises(ValueError):c.validate_cursor(dataclasses.replace(state,session_id="other"),rows)
        with self.assertRaises(ValueError):c.validate_cursor(dataclasses.replace(state,prefix_sha256="0"*64),rows)
        self.assertNotEqual(c.initial_cursor(rows,"SPIKE-STATEFUL",replica="timing:0").session_id,state.session_id)
        for i,expect in enumerate([(4,4,4),(8,8,8),(8,12,12),(8,12,12),(12,16,12),
                                  (16,16,16),(20,20,20),(24,20,20)],1):
            self.assertEqual(c.expected_clocks(rows,i),expect)

    def test_readout_and_toy_threshold_formulas_only(self):
        # These invented summary counts are not produced by the dataset or
        # candidate: exercise exact acceptance boundaries without outcomes.
        def row(correct=100,classified=180,glitch=6,switch=6,stable=40,unsupported=4):
            return dict(correct=correct,classified=classified,glitch_correct=glitch,
                        switch_correct=switch,stable_correct=stable,unsupported_classified=unsupported)
        metrics={a:row() for a in c.ARMS}
        metrics[c.ARMS[1]]=row(102,171,8,5,39,4)
        metrics[c.ARMS[3]]=row(classified=171)
        z=c.decisions(metrics)
        self.assertTrue(z["toy_history_gate"] and z["toy_nonzero_recurrence_gate"])
        self.assertFalse(z["matched_ema_control_disadvantage"] or z["default_promoted"])
        for key,val in (("classified",170),("glitch_correct",7),("switch_correct",4),
                        ("stable_correct",38),("unsupported_classified",5),("correct",99)):
            candidate=dict(metrics[c.ARMS[1]]);candidate[key]=val
            altered={**metrics,c.ARMS[1]:candidate}
            self.assertFalse(c.decisions(altered)["toy_history_gate"],key)
        for value in (-.2,0.,.2,None):
            self.assertIsNone(c.readout_scalar(value))
        self.assertEqual((c.readout_scalar(-.20001),c.readout_scalar(.20001)),(-1,1))
        with self.assertRaises(ValueError):c.readout_scalar(float("nan"))

    def test_resource_denominators_and_disabled_worker(self):
        inputs,_=c.generate()
        windows=lambda names:sum(len(p.packets) for p in inputs if p.episode in names)
        self.assertEqual(windows(c.RESUME_EPISODES),64)
        self.assertEqual(windows(c.INTERLEAVE_EPISODES),48)
        self.assertEqual(windows(c.TIMING_EPISODES),40)
        self.assertEqual(3*672+2*112+3*(5*40+3),2849)
        self.assertEqual(r.metadata()["planned_b_step_upper_bound"],11396)
        self.assertEqual(r.metadata()["planned_b_neuron_update_upper_bound"],22792)
        with self.assertRaisesRegex(RuntimeError,"transfer_release_disabled"):r.execute_transfer()
        with self.assertRaisesRegex(ValueError,"release_disabled"):r._worker()
        with self.assertRaisesRegex(ValueError,"release_disabled"):r.Runtime(None)
        with patch.object(r.Runtime,"__init__",side_effect=AssertionError("model construction forbidden")):
            self.assertEqual(r.metadata()["status"],"UNEXECUTED")


class InventedBindingAndAccountingFixtures(TestCase):
    def test_outer_checkpoint_binds_cursor_model_session_without_native_execution(self):
        inputs,_=c.generate()
        rows=c.episode_inputs(inputs,"absence:0")
        arm="SPIKE-STATEFUL";cursor=c.initial_cursor(rows,arm)
        for case in rows[:4]:cursor=c.next_cursor(cursor,rows,case)
        class FakeAdapter:
            def to_sections(self,state):
                return {"manufactured_stub":{"id":state.session_id,"clocks":list(state.logical_steps)}}
            def from_sections(self,sections,*,session_id):
                value=sections["manufactured_stub"]
                if value["id"]!=session_id:raise ValueError("wrong session")
                return SimpleNamespace(session_id=session_id,logical_steps=tuple(value["clocks"]))
        class FakeRuntime:
            t=SimpleNamespace(is_tensor=lambda _:False)
            a_sha="synthetic-only-A-seal"
            bindings={arm:"synthetic-only-B-seal"}
            def verify_model(self):pass
        runtime=FakeRuntime();adapter=FakeAdapter()
        state=SimpleNamespace(session_id=cursor.session_id,logical_steps=(8,12,12))
        binding="synthetic-outer-seal"
        saved=r._seal_checkpoint(runtime,arm,cursor,rows,adapter,state,binding)
        restored=r._restore_checkpoint(runtime,arm,saved,cursor,rows,adapter,binding)
        self.assertEqual(restored.logical_steps,state.logical_steps)
        with self.assertRaises(ValueError):
            r._restore_checkpoint(runtime,arm,saved,c.next_cursor(cursor,rows,rows[4]),rows,adapter,binding)
        with self.assertRaises(ValueError):r._restore_checkpoint(runtime,arm,saved,cursor,rows,adapter,"other")
        runtime.a_sha="changed-A"
        with self.assertRaises(ValueError):r._restore_checkpoint(runtime,arm,saved,cursor,rows,adapter,binding)
        runtime.a_sha="synthetic-only-A-seal"
        saved["payload"]["native"]["manufactured_stub"]["clocks"][0]+=4
        # Even a recomputed envelope digest cannot allow inconsistent clocks.
        saved["sha256"]=r._value_digest(saved["payload"],runtime.t)
        with self.assertRaises(ValueError):r._restore_checkpoint(runtime,arm,saved,cursor,rows,adapter,binding)

    def test_native_observer_partial_failure_and_adjacent_success_stubs(self):
        class Spikes:
            shape=(4,1,2)
            def sum(self):return 3
            def any(self,dim):return SimpleNamespace(sum=lambda:2)
        one=SimpleNamespace(simulate=lambda current,**kwargs:SimpleNamespace(spikes=Spikes()))
        def fail(*args,**kwargs):raise ValueError("invented native failure")
        two=SimpleNamespace(simulate=fail)
        adapter=SimpleNamespace(_prepared=(one,two))
        meter=r.Meter()
        current=SimpleNamespace(shape=(4,1,2))
        original=one.simulate
        with r._observe_native(adapter,meter):
            one.simulate(current)
            with self.assertRaisesRegex(ValueError,"invented native failure"):two.simulate(current)
        self.assertIs(one.simulate,original)
        self.assertEqual((meter.requested_windows,meter.requested_steps,meter.completed_windows,
                          meter.completed_steps,meter.failed_calls),(2,8,1,4,1))
        self.assertEqual(meter.trace_records[0]["active_neurons"],2)
        self.assertEqual(meter.trace_records[1]["status"],"FAILED")

    def test_invented_timing_summary_not_measured(self):
        rows=[{"ns":v,"valid":i%2,"repetition":0} for i,v in enumerate([1,2,5,10])]
        z=r._timing_summary(rows)
        self.assertEqual(z["overall"],{"count":4,"median_ns":3.5,"p95_ns":10})
        self.assertEqual(z["by_valid_channels"]["3"]["count"],0)
        self.assertIsNone(z["by_repetition"]["4"]["median_ns"])


class InventedProvenanceAndRecoveryFixtures(TestCase):
    def _fake_tree_and_receipt(self):
        # All objects are invented; this is not the current Git checkout or an
        # observed import closure. No Git subprocess or loader is run.
        paths=set(p._CANDIDATE_PATHS)
        modules={name:[name.replace(".","/")+("/__init__.py" if name=="evaluation" else ".py"),""]
                 for name in p._REQUIRED_MODULES}
        modules["core.dynamics.adaptive_dynamics"][0]="core/_legacy/adaptive_dynamics.py"
        modules["evaluation.invented_eager_dependency"]=["evaluation/invented_eager_dependency.py",""]
        paths.update(v[0] for v in modules.values())
        tree={name:["100644","blob",p.blob_id(name.encode("ascii"))] for name in paths}
        for item in modules.values():item[1]=tree[item[0]][2]
        receipt={"schema":"spiking-transfer-final-checkout-v1",
                 "commit":"1"*40,"tree":"2"*40,"tree_inventory_sha256":p.seal(tree),
                 "candidate_blobs":{path:tree[path][2] for path in p._CANDIDATE_PATHS},
                 "repo_module_blobs":modules,"repo_namespace_dirs":{},
                 "environment_sha256":"3"*64,"observed_loader_receipt_sha256":"4"*64}
        return tree,receipt

    def test_invented_whole_tree_and_import_receipt_refusals(self):
        tree,receipt=self._fake_tree_and_receipt()
        approved=p.seal(receipt)
        self.assertEqual(p.verify_receipt(receipt,approved,tree),approved)
        with self.assertRaisesRegex(ValueError,"digest mismatch"):
            p.verify_receipt(receipt,"0"*64,tree)
        changed={**tree,"unlisted_new_source.py":["100644","blob","9"*40]}
        with self.assertRaisesRegex(ValueError,"complete tracked-tree"):
            p.verify_receipt(receipt,approved,changed)
        changed_modules=dict(receipt["repo_module_blobs"])
        del changed_modules["evaluation"]
        altered={**receipt,"repo_module_blobs":changed_modules}
        with self.assertRaisesRegex(ValueError,"inventory incomplete"):
            p.verify_receipt(altered,p.seal(altered),tree)
        changed_modules=dict(receipt["repo_module_blobs"])
        changed_modules["evaluation.invented_eager_dependency"]=["outside/module.py","9"*40]
        altered={**receipt,"repo_module_blobs":changed_modules}
        with self.assertRaisesRegex(ValueError,"exact regular tracked"):
            p.verify_receipt(altered,p.seal(altered),tree)
        changed_modules=dict(receipt["repo_module_blobs"])
        changed_modules["perception.sensory_agent"]=receipt["repo_module_blobs"]["perception.contracts"]
        altered={**receipt,"repo_module_blobs":changed_modules}
        with self.assertRaisesRegex(ValueError,"unexpected source"):
            p.verify_receipt(altered,p.seal(altered),tree)
        altered={**receipt,"observed_loader_receipt_sha256":""}
        with self.assertRaisesRegex(ValueError,"loader seal missing"):
            p.verify_receipt(altered,p.seal(altered),tree)

    def test_invented_tree_index_and_dirty_status_parsers(self):
        tree,_=self._fake_tree_and_receipt()
        raw=b"".join(f"{mode} {kind} {oid}\t{name}\0".encode("ascii")
                     for name,(mode,kind,oid) in sorted(tree.items()))
        index=b"".join(f"H {name}\0".encode("ascii") for name in sorted(tree))
        self.assertEqual(p.parse_tree(raw),tree)
        p.verify_clean_inventory(tree,index,b"")
        with self.assertRaisesRegex(ValueError,"dirty"):
            p.verify_clean_inventory(tree,index,b"!! ignored.pyc\0")
        with self.assertRaisesRegex(ValueError,"nonordinary"):
            p.verify_clean_inventory(tree,b"h "+index[2:],b"")
        with self.assertRaisesRegex(ValueError,"nonordinary"):
            p.verify_clean_inventory(tree,b"S "+index[2:],b"")
        with self.assertRaisesRegex(ValueError,"duplicate"):
            p.parse_tree(raw+raw)
        with self.assertRaisesRegex(ValueError,"noncanonical"):
            p.parse_tree(b"100644 blob "+b"1"*40+b"\t../outside.py\0")
        with self.assertRaisesRegex(ValueError,"incomplete tree"):
            p.parse_tree(raw[:-1])
        self.assertFalse(r.metadata()["exact_final_checkout_verified"])
        self.assertFalse(r.metadata()["loader_closure_verified"])

    def test_invented_first_recovery_counts_and_missing_rows(self):
        # Invented evaluator rows only, not a prediction or generated outcome.
        targets=tuple(c.TargetTick(f"{family}:{j}",family,4,1,0,"SUPPORTED",None)
                      for family in ("glitch","absence") for j in range(6))
        prior=dict(status="NO_VALID_MODALITY",logical_steps=[8,12,12])
        sample=dict(prediction=None,status="NO_SPIKE_RATE",mask=[[True,True,False]],
                    rates=[[0.,0.,0.]],weights=[[0.,0.,0.]],logical_steps=[12,16,12])
        records={("absence:0",3):prior,("absence:0",4):sample,
                 ("glitch:1",4):{**sample,"prediction":-1,"status":"READY"}}
        report=r._first_recovery(records,targets)
        self.assertEqual(report["absence"]["counts"],{"correct":0,"wrong":0,"abstain":1,"missing":5})
        self.assertEqual(report["glitch"]["counts"],{"correct":0,"wrong":1,"abstain":0,"missing":5})
        self.assertEqual(report["absence"]["rows"][0]["prior_logical_steps"],[8,12,12])
        self.assertEqual(report["absence"]["rows"][0]["logical_steps"],[12,16,12])
        self.assertEqual(report["absence"]["rows"][0]["prior_status"],"NO_VALID_MODALITY")
        self.assertIsNone(report["glitch"]["rows"][1]["prior_status"])
        self.assertEqual(report["glitch"]["rows"][0],{"episode":"glitch:0","tick":4,"outcome":"missing"})
        self.assertEqual(r.metadata()["first_recovery_schedule"],{"glitch:4":6,"absence:4":6})


if __name__=="__main__":
    main()
