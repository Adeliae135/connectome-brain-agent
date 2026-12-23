import unittest

from data.empirical.human_patchseq import count_distribution as c


class CountDistributionTest(unittest.TestCase):
    def test_weighted_crps_point_and_two_point(self):
        d=c.distribution([(2,1.)])
        self.assertEqual(d.crps(5),3.)
        self.assertEqual(d.brier(0),1.)
        self.assertEqual(d.brier(3),0.)
        mix=c.distribution([(0,1.),(2,1.)])
        self.assertAlmostEqual(mix.crps(1),.5)
        self.assertAlmostEqual(mix.crps(3),1.5)
        self.assertAlmostEqual(mix.brier(0),.25)
        self.assertEqual(mix.mean,1.)

    def test_weighted_crps_matches_pair_definition(self):
        d=c.distribution([(0,1.),(2,2.),(7,3.)])
        for y in (0,1,5,10):
            expected=sum(w*abs(x-y) for x,w in zip(d.support,d.weights))-.5*sum(w*v*abs(x-z) for x,w in zip(d.support,d.weights) for z,v in zip(d.support,d.weights))
            self.assertAlmostEqual(d.crps(y),expected)

    def test_residual_level_balanced_and_nearest_tie(self):
        R=c.TrainingCount
        rows=[R(10000,1,0,2),R(10000,2,2,2),R(20000,3,5,3),R(40000,4,9,5)]
        model=c.fit_calibration(rows,train_levels=[10000,20000,40000],heldout_levels=[15000,30000])
        f=model.forecast(c.Query(15000,5,1))
        self.assertEqual(f["deterministic_adex"].support,(1,))
        d=f["training_residual_ensemble"]
        self.assertEqual(d.support,(0,1,3,5))
        self.assertEqual(d.weights,(1/6,1/6,1/3,1/3))
        d=f["nearest_training_command"]
        self.assertEqual(d.support,(0,2,5))
        self.assertEqual(d.weights,(.25,.25,.5))
        self.assertEqual(f["nearest_training_command"].score(0)["any_spike_brier"],.75**2)

    def test_no_heldout_outcome_leakage_and_fixed_training(self):
        R=c.TrainingCount
        records=[R(10000,1,0,1),R(20000,2,4,2),R(30000,3,10,5)]
        model=c.fit_calibration(records,train_levels=[10000,20000,30000],heldout_levels=[40000])
        query=c.Query(40000,4,5)
        frozen=model.forecast(query)
        for observed in (0,7,42):
            for forecast in frozen.values():
                forecast.score(observed)
        records.append(R(40000,4,42,5))
        self.assertEqual(model.forecast(query),frozen)
        with self.assertRaisesRegex(ValueError,"heldout"):
            c.fit_calibration(records,train_levels=[10000,20000,30000],heldout_levels=[40000])
        with self.assertRaisesRegex(ValueError,"heldout"):
            model.forecast(c.Query(40000,1,5))

    def test_insufficient_and_invalid_counts(self):
        with self.assertRaisesRegex(ValueError,"split"):
            c.fit_calibration([],train_levels=[10000,20000],heldout_levels=[30000])
        with self.assertRaisesRegex(ValueError,"missing"):
            c.fit_calibration([c.TrainingCount(10000,1,0,1)],train_levels=[10000,20000,30000],heldout_levels=[40000])
        for x in (-1,0.5,True):
            with self.assertRaises(ValueError):
                c.distribution([(x,1.)])
        with self.assertRaises(ValueError):
            c.DiscreteForecast((0,1),(.4,.4))


if __name__=="__main__":
    unittest.main()
