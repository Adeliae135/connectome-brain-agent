import json
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import numpy as np

from data.empirical.human_patchseq import additional_active as m
from data.empirical.human_patchseq import l1_voltage_calibration as v
from data.empirical.human_patchseq import persistent_inward as p
from data.empirical.human_patchseq import prospective_001625 as c


def observation(k,number=1):
    t=np.arange(1000)*.1
    return m.ActiveObservation(number,k,0.,-65.,t,np.full(len(t),-65.),np.array([]))


class ProspectiveInwardTest(unittest.TestCase):
    def test_rest_zero_and_bounded_inward_current(self):
        volts=np.array([-80.,-65.,-60.,-45.,-30.])
        current=p.inward_current(volts,-65.,1.)
        np.testing.assert_array_equal(current[:2],0.)
        self.assertTrue(np.all(current[2:]>0))
        np.testing.assert_array_equal(p.inward_current(volts,-65.,0.),0.)

    def test_zero_conductance_exact_nesting(self):
        rows=[observation(20000),observation(80000,2)]
        with patch.object(m,"N_STEPS",1000):
            a=m.simulate(m.DEFAULT[None,:],rows,record=True,passive=m.PASSIVE)
            b=p.simulate(p.DEFAULT[None,:],rows,record=True,passive=m.PASSIVE)
            for x,y in zip(a,b):
                np.testing.assert_allclose(x,y,atol=0,rtol=0,equal_nan=True)
            self.assertEqual(m.compare(m.DEFAULT,rows,passive=m.PASSIVE),
                             p.compare(p.DEFAULT,rows,passive=m.PASSIVE))

    def test_zero_conductance_training_objective_parity(self):
        rows=[observation(10000),observation(80000,2)]
        keys=(10000,80000)
        with patch.object(m,"N_STEPS",1000):
            a=v.voltage_training_loss(m.DEFAULT[None,:],rows,train_levels=keys,passive=m.PASSIVE)
            b=p.training_loss(p.DEFAULT[None,:],rows,train_levels=keys,passive=m.PASSIVE)
            np.testing.assert_allclose(a,b,atol=1e-12,rtol=0)
            with self.assertRaisesRegex(ValueError,"heldout"):
                p.training_loss(p.DEFAULT[None,:],rows,train_levels=(10000,),passive=m.PASSIVE)

    def test_paired_search_budget_and_original_six_draws(self):
        calls=[]
        def objective(params,rows,*,train_levels,passive):
            calls.append(params.copy())
            return np.sum((params-p.DEFAULT)**2,axis=1)
        with patch.object(p,"training_loss",objective):
            chosen,loss,default=p.fit_train([observation(10000),observation(20000)],train_levels=(10000,20000),passive=m.PASSIVE)
        self.assertEqual([len(x) for x in calls],[m.SEARCH_COUNT+1,m.REFINE_COUNT+1])
        rng=np.random.default_rng(m.SEED)
        np.testing.assert_array_equal(calls[0][1:,:6],rng.uniform(m.LOW,m.HIGH,(m.SEARCH_COUNT,len(m.NAMES))))
        np.testing.assert_array_equal(chosen,p.DEFAULT)
        self.assertEqual(loss,default)

    def test_missing_and_ineligible_do_not_fit(self):
        with self.assertRaisesRegex(ValueError,"missing"):
            p.fit_train([observation(10000)],train_levels=(10000,20000),passive=m.PASSIVE)
        with patch.object(p,"fit_train",side_effect=AssertionError("ineligible fitted")):
            r=c.evaluate({"active_preflight":{"status":"not_eligible_passive_criteria"}},[])
        self.assertFalse(r["parameters_optimized"])

    def test_prospective_dropout_does_not_reassign_locked_level(self):
        electrode=object()
        def series(kind,number,data):
            x=type(kind,(),{})()
            x.sweep_number=number;x.electrode=electrode;x.stimulus_description="test"
            x.rate=1000.;x.starting_time=0.;x.unit="volts" if kind=="CurrentClampSeries" else "amperes"
            x.data=data;x.conversion=1.;x.offset=0.
            return x
        response={};stimulus={}
        for i,level in enumerate((10,20,30,40,50),1):
            vv=np.full(1300,-.065);ii=np.zeros(1300);ii[150:1150]=level*1e-12
            if level==20: vv[400:1250]=0.
            response[str(i)]=series("CurrentClampSeries",i,vv)
            stimulus[str(i)]=series("CurrentClampStimulusSeries",i,ii)
        n=SimpleNamespace(subject=SimpleNamespace(species="Homo sapiens"),
                          acquisition=response,stimulus=stimulus)
        inv,neg,pos,active,rows=c.inspect_nwb(n)
        self.assertEqual(inv["current_clamp_pairs"],5)
        self.assertEqual(len(rows),4)
        self.assertEqual(active[1]["status"],"suspected_zero_flatline_through_recovery")
        pre=c.raw.active_preflight(active,"exploratory_criteria_pass")
        self.assertEqual(pre["split_levels_pA"]["heldout"],[20.])
        self.assertEqual(pre["missing_heldout_levels_pA"],[20.])
        self.assertEqual(pre["status"],"insufficient_quality_after_locked_split")

    def test_predeclared_distinct_cohort_manifest(self):
        r=json.loads(c.COHORT.read_text())
        self.assertEqual(r["version"],"0.251020.1639")
        self.assertEqual(len({x["asset_id"] for x in r["assets"]}),6)
        self.assertEqual(sum(x["bytes"] for x in r["assets"]),214037327)
        self.assertEqual(r["raw_bytes_downloaded"],0)


if __name__=="__main__":
    unittest.main()
