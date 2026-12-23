import unittest
from unittest.mock import patch
import numpy as np

from data.empirical.human_patchseq import additional_active as m
from data.empirical.human_patchseq import l1_voltage_calibration as v
from data.empirical.human_patchseq import dual_adaptation as d


def observation(k,number=1):
    t=np.arange(2000)*.1
    return m.ActiveObservation(number,k,0.,-65.,t,np.full(len(t),-65.),np.array([]))


class DualAdaptationTest(unittest.TestCase):
    def test_increment_split(self):
        b=np.array([0.,20.,120.])
        f=np.array([.25,.5,1.])
        slow,fast=d.split_spike_increment(b,f)
        np.testing.assert_allclose(slow+fast,b,atol=0,rtol=0)
        self.assertTrue(np.all(slow>=0) and np.all(fast>=0))
        self.assertLess(d.FAST_TAU_MS,m.LOW[4])

    def test_exact_zero_fraction_nesting_including_spikes(self):
        rows=[observation(10000),observation(180000,2)]
        with patch.object(m,"N_STEPS",2000):
            a=m.simulate(m.DEFAULT[None,:],rows,record=True,passive=m.PASSIVE)
            b=d.simulate(d.DEFAULT[None,:],rows,record=True,passive=m.PASSIVE)
            self.assertGreater(a[0].sum(),0)
            for x,y in zip(a,b):
                np.testing.assert_allclose(x,y,atol=0,rtol=0,equal_nan=True)
            self.assertEqual(m.compare(m.DEFAULT,rows,passive=m.PASSIVE),d.compare(d.DEFAULT,rows,passive=m.PASSIVE))

    def test_fast_fraction_changes_post_spike_dynamics_not_onset(self):
        rows=[observation(180000)]
        p=d.DEFAULT.copy();p[-1]=.5
        with patch.object(m,"N_STEPS",2000):
            a=d.simulate(d.DEFAULT[None,:],rows,record=True,passive=m.PASSIVE)
            b=d.simulate(p[None,:],rows,record=True,passive=m.PASSIVE)
            np.testing.assert_array_equal(a[1],b[1])
            first=np.flatnonzero(a[-1][:,0,0])[0]+1
            np.testing.assert_array_equal(a[3][:first+1],b[3][:first+1])
            self.assertFalse(np.array_equal(a[3][first+1:],b[3][first+1:]))
            p[-1]=1.01
            with self.assertRaisesRegex(ValueError,"invalid extended"):
                d.simulate(p[None,:],rows,passive=m.PASSIVE)

    def test_exact_zero_fraction_objective_parity(self):
        rows=[observation(10000),observation(180000,2)]
        keys=(10000,180000)
        with patch.object(m,"N_STEPS",2000):
            a=v.voltage_training_loss(m.DEFAULT[None,:],rows,train_levels=keys,passive=m.PASSIVE)
            b=d.training_loss(d.DEFAULT[None,:],rows,train_levels=keys,passive=m.PASSIVE)
            np.testing.assert_allclose(a,b,atol=1e-12,rtol=0)
            with self.assertRaisesRegex(ValueError,"heldout"):
                d.training_loss(d.DEFAULT[None,:],rows,train_levels=(10000,),passive=m.PASSIVE)

    def test_equal_search_budget_and_original_draws(self):
        calls=[]
        def objective(params,rows,*,train_levels,passive):
            calls.append(params.copy())
            return np.sum((params-d.DEFAULT)**2,axis=1)
        with patch.object(d,"training_loss",objective):
            got,loss,default=d.fit_train([observation(10000),observation(20000)],train_levels=(10000,20000),passive=m.PASSIVE)
        self.assertEqual([len(x) for x in calls],[m.SEARCH_COUNT+1,m.REFINE_COUNT+1])
        rng=np.random.default_rng(m.SEED)
        np.testing.assert_array_equal(calls[0][1:,:6],rng.uniform(m.LOW,m.HIGH,(m.SEARCH_COUNT,len(m.NAMES))))
        np.testing.assert_array_equal(got,d.DEFAULT)
        self.assertEqual(loss,default)
        with self.assertRaisesRegex(ValueError,"missing"):
            d.fit_train([observation(10000)],train_levels=(10000,20000),passive=m.PASSIVE)


if __name__=="__main__":
    unittest.main()
