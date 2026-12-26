"""No network or recording access: first-event score, leakage and selector checks."""
import hashlib
import json
import math
from pathlib import Path
import unittest
from unittest.mock import patch

from data.empirical.human_patchseq import first_event_forecast as f
from data.empirical.human_patchseq import discover_l1_first_event as discovery


class FirstEventTests(unittest.TestCase):
    @staticmethod
    def fit(hold=(12000,)):
        rows = [f.TrainingFirstEvent(k,i,t,1000.) for i,(k,t) in enumerate(
            [(5000,None),(10000,None),(10000,None),(20000,200.),(20000,400.)])]
        return f.fit(rows,(5000,10000,20000),hold)

    def test_repository_adex_adapter_reads_only_pre_step_inputs(self):
        from data.empirical.human_patchseq import additional_active as model
        class NoResponse:
            initial_mV = -69.
            holding_pA = 0.
            def __init__(self,key,i): self.level_key,self.sweep_number=key,i
            @property
            def response_mV(self): raise AssertionError("heldout response leaked")
            @property
            def spikes_ms(self): raise AssertionError("heldout event leaked")
        result=f.queries_from_adex(model.DEFAULT,[NoResponse(1000,3),NoResponse(240000,4)],
                                   passive=model.PASSIVE)
        self.assertIsNone(result[0].adex_first_ms)
        self.assertTrue(0.<result[1].adex_first_ms<=1000.)
        self.assertEqual([x.sweep_number for x in result],[3,4])

    def test_analytic_mixture_brier_integral(self):
        # 50% at 200 ms, 50% silent; observed at 400 ms.
        d = f.Distribution(((200.,.5),),.5)
        score = d.score(400.,observed_ms=1000.)
        self.assertAlmostEqual(score["first_event_ibs"],.20)
        self.assertAlmostEqual(score["any_event_brier"],.25)

    def test_deterministic_loss_is_absolute_clipped_time_difference(self):
        d = f.Distribution(((250.,1.),),0.)
        self.assertAlmostEqual(d.score(750.,observed_ms=1000.)["first_event_ibs"],.5)
        self.assertAlmostEqual(d.score(None,observed_ms=1000.)["first_event_ibs"],.75)
        self.assertEqual(d.score(250.,observed_ms=1000.)["first_event_ibs"],0.)

    def test_endpoint_is_distinct_from_silence(self):
        d = f.Distribution(((1000.,1.),),0.)
        self.assertEqual(d.score(None,observed_ms=1000.),{"first_event_ibs":0.,"any_event_brier":1.})
        self.assertEqual(d.score(1000.,observed_ms=1000.),{"first_event_ibs":0.,"any_event_brier":0.})
        self.assertEqual(f.Distribution((),1.).score(0.,observed_ms=1000.)["first_event_ibs"],1.)

    def test_interpolation_and_unequal_repeats(self):
        p = self.fit().forecast(f.Query(12000,100,None))
        d = p["forecasts"]["bracket_interpolation"]
        self.assertTrue(p["dense_near_onset_training_bracket"])
        self.assertEqual(p["bracket_keys"],(10000,20000))
        self.assertAlmostEqual(d.silent_mass,.8)
        self.assertEqual(d.events,((200.,.1),(400.,.1)))
        self.assertEqual(p["forecasts"]["nearest_command"].silent_mass,1.)

    def test_tie_is_not_cherry_picked(self):
        p=self.fit((15000,)).forecast(f.Query(15000,9,10.))
        self.assertEqual(p["forecasts"]["nearest_command"],p["forecasts"]["bracket_interpolation"])

    def test_no_extrapolation_and_all_denominators_retained(self):
        model=self.fit((12000,25000));pred=f.predict_batch(model,[f.Query(12000,50,None),f.Query(25000,51,30.)])
        self.assertEqual(pred[51][1]["status"],"out_of_bracket")
        r=f.score_batch(pred,[f.TrainingFirstEvent(12000,50,None,1000),f.TrainingFirstEvent(25000,51,0.,1000)])
        self.assertEqual((r["heldout_sweeps"],r["out_of_bracket"],r["scopes"]["all_bracketed"]["scored_sweeps"]),(2,1,1))

    def test_training_leakage_and_ambiguous_splits(self):
        good=[f.TrainingFirstEvent(k,i,None,1000) for i,k in enumerate((5000,10000,20000))]
        for rows,t,h in [(good+[f.TrainingFirstEvent(12000,4,3.,1000)],(5000,10000,20000),(12000,)),
                         (good+[good[0]],(5000,10000,20000),(12000,)),(good[:2],(5000,10000,20000),(12000,)),
                         (good,(5000,10000,20000),(10000,)),(good,(5000,10000,20000),(12000,12000))]:
            with self.assertRaises(ValueError): f.fit(rows,t,h)
        with self.assertRaises(ValueError): self.fit().forecast(f.Query(12000,1,None))
        with self.assertRaises(ValueError): self.fit().forecast(f.Query(10000,30,None))

    def test_qc_rejects_partial_invalid_or_nonfinite(self):
        for bad in (-.01,1000.01,float("inf"),float("nan"),True):
            with self.assertRaises(ValueError): self.fit().forecast(f.Query(12000,8,bad))
        for obs in (999.999,float("nan"),True):
            with self.assertRaises(ValueError): f.Distribution((),1.).score(None,observed_ms=obs)
            with self.assertRaises(ValueError): f.fit([f.TrainingFirstEvent(5000,1,None,obs)],(5000,10000,20000),(12000,))

    def test_scoring_does_not_change_forecasts_and_uses_equal_levels(self):
        # Holdout 12 pA is repeated. AdEx predicts silence throughout, whereas
        # 12 pA is observed silent and 15 pA fires at 0. Average must equal .5.
        pred=f.predict_batch(self.fit((12000,15000)),[f.Query(12000,10,None),f.Query(12000,11,None),f.Query(15000,12,None)])
        obs=[f.TrainingFirstEvent(12000,10,None,1000),f.TrainingFirstEvent(12000,11,None,1000),f.TrainingFirstEvent(15000,12,0.,1000)]
        original=repr(pred)
        s=f.score_batch(pred,obs)["scopes"]["all_bracketed"]
        self.assertEqual(s["means"]["deterministic_adex"],{"first_event_ibs":.5,"any_event_brier":.5})
        self.assertEqual(s["scored_levels"],2)
        self.assertEqual(repr(pred),original)

    def test_missing_repeated_or_mismatched_heldout_rejected(self):
        m=self.fit()
        with self.assertRaises(ValueError): f.predict_batch(m,[])
        with self.assertRaises(ValueError): f.predict_batch(m,[f.Query(12000,10,None)]*2)
        p=f.predict_batch(m,[f.Query(12000,10,None)])
        row=f.TrainingFirstEvent(12000,10,None,1000)
        for obs in ([],[row,row],[f.TrainingFirstEvent(13000,10,5,1000)]):
            with self.assertRaises(ValueError): f.score_batch(p,obs)

    def test_complete_cohort_including_qc_failures_and_multifile_gate(self):
        def cell(y, n):
            vals={name:{"first_event_ibs":loss,"any_event_brier":.1} for name,loss in
                  (("deterministic_adex",.5),("nearest_command",.4),("bracket_interpolation",.2))}
            z={"means":vals,"scored_sweeps":n,"observed_event_sweeps":y,"observed_silent_sweeps":n-y}
            return {"scopes":{"all_bracketed":z,"dense_near_onset":{"means":None}}}
        data={"a":cell(1,2),"b":cell(2,3),"c":cell(1,100),"d":None}
        out=f.summarize_cohort(data.keys(),data)
        r=out["scopes"]["all_bracketed"]
        self.assertEqual((r["decision"],r["scorable_files"],r["paired_ibs_wins"]["nearest_command"]),
                         ("forecast_only_gate_met",3,3))
        self.assertEqual(out["qc_or_identity_ineligible_files"],1)
        self.assertEqual(out["scopes"]["dense_near_onset"]["decision"],"insufficient")
        data["b"]=data["c"]=cell(0,4)
        self.assertEqual(f.summarize_cohort(data,data)["scopes"]["all_bracketed"]["decision"],"insufficient")
        with self.assertRaises(ValueError): f.summarize_cohort(["a","b","c"],data)
        with self.assertRaises(ValueError): f.summarize_cohort(["a","a","b","c","d"],data)

    def test_all_ties_or_competing_control_prevent_claims(self):
        def cell(forecast,nearest):
            vals={name:{"first_event_ibs":loss,"any_event_brier":end} for name,loss,end in
                  (("deterministic_adex",.8,.4),("nearest_command",nearest,.3),
                   ("bracket_interpolation",forecast,.3))}
            z={"means":vals,"scored_sweeps":2,"observed_event_sweeps":1,"observed_silent_sweeps":1}
            return {"scopes":{"all_bracketed":z,"dense_near_onset":z}}
        result={i:cell(0.,0.) for i in range(3)}
        out=f.summarize_cohort(result,result)["scopes"]["all_bracketed"]
        self.assertEqual(out["decision"],"forecast_only_gate_not_met")
        result[1]=result[2]=cell(.4,.3)
        self.assertEqual(f.summarize_cohort(result,result)["scopes"]["dense_near_onset"]["decision"],
                         "forecast_only_gate_not_met")

    def test_invalid_distributions_fail(self):
        for es,s in [(((1.,.4),(1.,.5)),.1),(((2.,.5),(1.,.5)),0),(((None,.5),),.5),((),.5),(((1.,math.nan),),.5)]:
            with self.assertRaises(ValueError): f.Distribution(es,s)


class SelectionTests(unittest.TestCase):
    def test_all_historical_files_and_unique_prior_l1_groups(self):
        ids,digests = discovery.prior_assets()
        self.assertEqual((len(ids),len(digests)),(50,50))
        self.assertEqual(len(discovery.prior_groups()),28)
        self.assertTrue(discovery.prior_groups() <= ids)

    def test_frozen_pins_are_disjoint_bounded_and_metadata_only(self):
        manifest=json.loads(Path(discovery.__file__).with_name("l1_first_event_cohort.json").read_text(encoding="utf-8"))
        pins=manifest["assets"]
        self.assertEqual((manifest["dataset_id"],manifest["version"],manifest["license"]),
                         (discovery.DATASET,discovery.VERSION,discovery.LICENSE))
        self.assertEqual((manifest["status"],manifest["ranked"],len(pins),manifest["eligible_unused_groups"]),
                         ("metadata_pins_ready",5,5,25))
        canonical=json.dumps(pins,sort_keys=True,separators=(",",":")).encode()
        self.assertEqual(hashlib.sha256(canonical).hexdigest(),
                         "e62e1f5a88ba2cb5eb0f58a8728fafee379e7247128a1b76ba66ab80b4813db3")
        ids,hashes=discovery.prior_assets()
        self.assertFalse({a["asset_id"] for a in pins} & ids)
        self.assertFalse({a["sha256"] for a in pins} & hashes)
        self.assertEqual((sum(a["bytes"] for a in pins),manifest["planned_bytes"],manifest["raw_bytes_downloaded"]),
                         (230571781,230571781,0))
        self.assertTrue(all(0<a["bytes"]<=discovery.MAX_ASSET_BYTES for a in pins))
        self.assertLessEqual(manifest["planned_bytes"],discovery.MAX_TOTAL_BYTES)

    def test_selection_disjoint_repeatable_and_bounded(self):
        rows=[{"asset_id":f"i{i}-{j}","path":f"sub-{i}/f{j}.nwb","size":(j+1)*11_000_000} for i in range(38) for j in range(3)]
        rows += [{"asset_id":"too","path":"sub-a/a.nwb","size":80_000_001},{"asset_id":"no","path":"sub-c/a.tsv","size":3}]
        excluded={f"i{i}-0" for i in range(28)}
        selected,n=discovery.rank(rows,excluded)
        self.assertEqual(discovery.rank(list(reversed(rows)),excluded),(selected,n))
        self.assertEqual((n,len(selected)),(10,6))
        self.assertEqual(len({r["path"].split("/")[0] for r in selected}),len(selected))
        self.assertLessEqual(sum(r["size"] for r in selected),discovery.MAX_TOTAL_BYTES)
        self.assertTrue(all(r["asset_id"].endswith("-2") and int(r["path"].split("/")[0][4:])>=28 for r in selected))
        with self.assertRaises(ValueError): discovery.rank(rows+[rows[0]],excluded)
        with self.assertRaises(ValueError): discovery.rank(rows,excluded|{"missing"})

    def test_insufficient_disjoint_pins_never_ready(self):
        ids={str(i) for i in range(50)};hashes={str(i) for i in range(50)}
        rows=[{"asset_id":str(i),"path":f"sub-{i}/a.nwb","size":10} for i in range(53)]
        with patch.object(discovery,"release_inventory",return_value=({},rows)),patch.object(discovery,"prior_assets",return_value=(ids,hashes)),patch.object(discovery,"prior_groups",return_value={str(i) for i in range(28)}),patch.object(discovery,"verify_pins",return_value=([{"bytes":10}],5)):
            m=discovery.discover()
        self.assertEqual((m["verified_metadata"],m["assets"],m["planned_bytes"],m["raw_bytes_downloaded"]),(1,[],0,0))
        self.assertEqual(m["status"],"insufficient_disjoint_metadata")


if __name__ == "__main__":
    unittest.main()
