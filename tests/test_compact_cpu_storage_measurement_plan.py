"""Tiny fabricated scheduling/distribution tests, not actual measurement."""
import unittest
from evaluation.compact_cpu_storage_measurement_plan import (
    plan, ordered_pairs, paired_distribution, distribution, STEPS, PREFIX, COMPARISONS,
)


class CompactCPUStorageMeasurementPlan(unittest.TestCase):
    def test_frozen_work_and_profiles(self):
        for name in ("smoke","screen"):
            p=plan(name)
            # One prefix and one reference continuation per workload; per
            # pair two monolithics, four split parts, plus every stream.
            per_workload=PREFIX+STEPS + len(COMPARISONS)*2*STEPS*(2+p.warmups+p.repeats)
            self.assertEqual(p.max_simulated_outer_steps,len(p.sizes)*len(p.regimes)*per_workload)
            self.assertLessEqual(max(p.sizes),1024)
        self.assertFalse(plan("smoke").measurement_claim_allowed)
        self.assertTrue(plan("screen").measurement_claim_allowed)
        with self.assertRaises(ValueError): plan("large")

    def test_balanced_orders_and_paired_samples(self):
        for repeats in (2,6):
            for offset in (0,1):
                orders=ordered_pairs(repeats,offset)
                self.assertEqual(sum(x[0]=="baseline" for x in orders),repeats//2)
                self.assertEqual(sum(x[0]=="candidate" for x in orders),repeats//2)
        result=paired_distribution([20,30,20,30,20,30],[10,60,20,30,40,15])
        self.assertEqual(result["baseline"]["median_ns"],25)
        self.assertEqual(result["paired_baseline_over_candidate"],[2,.5,1,1,.5,2])
        self.assertEqual(result["paired_median_ratio"],1)
        self.assertEqual((result["candidate_wins"],result["candidate_slower"],result["ties"]),(2,2,2))

    def test_reject_incomplete_or_invalid_results(self):
        for bad in ([0,1],[True,1],[1],[1,2,3],[1.,2]):
            with self.subTest(samples=bad),self.assertRaises(ValueError): distribution(bad)
        with self.assertRaises(ValueError): paired_distribution([1,2],[1,2,3,4,5,6])
        with self.assertRaises(ValueError): ordered_pairs(4)


if __name__=="__main__":
    unittest.main()
