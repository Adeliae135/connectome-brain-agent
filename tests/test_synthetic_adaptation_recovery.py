"""Checks for the bounded and predeclared fabricated recovery suite."""
from math import exp, isclose
import unittest

from evaluation import synthetic_adaptation_recovery as toy


class FabricatedAdaptationTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # One execution of the fixed suite; all case/seed outputs are retained.
        cls.records = toy.run_suite()
        cls.by_case = {name: tuple(r for r in cls.records if r["case"] == name)
                       for name, _, _, _ in toy.CASES}

    def test_frozen_complete_inventory(self):
        self.assertEqual(len(self.records), 40)
        self.assertEqual(tuple((r["case"], r["seed"]) for r in self.records),
                         tuple((c[0], seed) for c in toy.CASES for seed in toy.SEEDS))
        for r in self.records:
            self.assertEqual((r["train_points"], r["eval_points"]), (15, 15))
            self.assertEqual((r["train_protocol_count"], r["eval_protocol_count"]), (3, 3))
            self.assertEqual((r["train_single_candidates"], r["train_pair_candidates"]), (9, 36))
            self.assertEqual(r["scope"], "fabricated_observable_recovery_only")
            self.assertEqual(r["repeats_per_point"], 4)
            self.assertLessEqual(r["two_timescale"]["train_rmse_pA"],
                                 r["one_timescale"]["train_rmse_pA"] + 1e-12)

    def test_train_eval_patterns_are_disjoint(self):
        for a, b in ((toy.RICH_TRAIN, toy.RICH_EVAL), (toy.NARROW_TRAIN, toy.NARROW_EVAL)):
            self.assertEqual(set(a) & set(b), set())
            for p in a+b:
                self.assertEqual(p.events_ms[0], 0)
                self.assertEqual(len(p.probes), 5)
                self.assertTrue(all(x > p.events_ms[-1] for x in p.probes))
        self.assertEqual(toy.SEEDS, (19, 73, 211, 997))
        self.assertTrue(set(toy.SEEDS).isdisjoint(s+toy.EVAL_SEED_OFFSET for s in toy.SEEDS))

    def test_generation_with_independent_closed_form_values(self):
        p = toy.Protocol((0,20), (10,30))
        got = toy._generate((p,), ((10,4.), (100,2.)), 0., 3)[0]
        for value,t in zip(got,(30,50),strict=True):
            expect = 4*exp(-t/10) + 4*exp(-(t-20)/10) + 2*exp(-t/100) + 2*exp(-(t-20)/100)
            self.assertAlmostEqual(value, expect, places=13)

    def test_equal_timescale_truth_has_same_exact_curve_as_one(self):
        a = toy._generate(toy.RICH_TRAIN, toy.EQUAL, 0., 11)
        b = toy._generate(toy.RICH_TRAIN, toy.ONE, 0., 11)
        for y,z in zip(toy._flat(a),toy._flat(b),strict=True):
            self.assertTrue(isclose(y,z,rel_tol=1e-14,abs_tol=1e-14))

    def test_nnls_boundaries_and_interior(self):
        for y, expected in (((2.,3.), (2.,3.)), ((-2.,3.), (0.,3.)), ((-2.,-3.), (0.,0.))):
            fit=toy._double((8,20),(1.,0.),(0.,1.),y)
            self.assertEqual(fit.gains, expected)
        # An ill-conditioned but strictly positive 2-column design: exact
        # feasibility is separate from the downstream profile screen.
        f=toy._double((8,20),(1.,1.),(1.,1.0002),(5.,5.0006))
        self.assertAlmostEqual(f.gains[0],2.,places=6)
        self.assertAlmostEqual(f.gains[1],3.,places=6)

    def test_noise_draws_do_not_use_same_stream_between_roles(self):
        p = toy.Protocol((0,), (8,20,90))
        a = toy._generate((p,), (), 1., toy.SEEDS[0])
        b = toy._generate((p,), (), 1., toy.SEEDS[0]+toy.EVAL_SEED_OFFSET)
        self.assertNotEqual(a,b)
        self.assertEqual(a,toy._generate((p,), (), 1.,toy.SEEDS[0]))

    def test_exact_separated_recovery_has_two_scale_signature(self):
        for r in self.by_case["rich_two_exact"]:
            self.assertEqual(r["two_timescale"]["time_constants_ms"], (12,120))
            for got,want in zip(r["two_timescale"]["gains_pA"],(30.,18.),strict=True):
                self.assertAlmostEqual(got,want,places=10)
            self.assertLess(r["eval_two_rmse_pA"],1e-10)
            self.assertEqual(r["near_optimal_grid_pairs_ms"],((12,120),))
            self.assertEqual(r["signature"],"distinct_two_scale_signature_in_toy")

    def test_structural_negative_controls_are_not_two_scale_evidence(self):
        for case in ("rich_one_exact","rich_equal_exact","rich_near_exact","narrow_two_exact"):
            for r in self.by_case[case]:
                self.assertEqual(r["signature"],"no_supported_two_scale_signature_in_toy")
        for r in self.by_case["rich_near_exact"]:
            self.assertFalse(r["train_checks"]["separated"])
        for r in self.by_case["narrow_two_exact"]:
            self.assertFalse(r["train_checks"]["conditioned"])

    def test_signature_requires_all_training_checks_and_prediction_advantage(self):
        for r in self.records:
            self.assertTrue(r["near_optimal_grid_pairs_ms"])
            self.assertEqual(r["train_checks"]["unique_pair"],len(r["near_optimal_grid_pairs_ms"])==1)
            self.assertEqual(r["signature"]=="distinct_two_scale_signature_in_toy",
                             all(r["train_checks"].values()) and r["independent_pattern_advantage"])
            v=r["eval_one_mse_pA2"]-r["eval_two_mse_pA2"]
            self.assertEqual(v,r["eval_mse_reduction_pA2"])
            rel=r["eval_relative_mse_reduction"]
            self.assertEqual(r["independent_pattern_advantage"],
                             rel is not None and rel>=.20 and v>r["profile_tolerance_pA2"])
            self.assertNotIn("pass",r)
            self.assertNotIn("qualified",r)

    def test_external_input_and_unspecified_seeds_refused(self):
        for name, seed in (("actual",19), ("rich_two_exact",20), ("rich_two_exact",True),
                           ({"source":"fabricated"},19)):
            with self.assertRaises(ValueError):
                toy.run_case(name,seed)


if __name__ == "__main__":
    unittest.main()
