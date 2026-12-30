"""Fabricated deterministic regression; scope is one-step prediction only."""
import unittest
from evaluation import factorized_predictive_recombination as f

class RecombinationTests(unittest.TestCase):
    def test_guard_arithmetic(self):
        self.assertTrue(f.selftest())
    def test_frozen_recombination_control(self):
        result=f.run()
        self.assertTrue(result['overall'])
        self.assertEqual(result['evaluation_forecasts'],8064)
        self.assertEqual(len(result['seeds']),4)
        for row in result['seeds']:
            self.assertEqual(row['TRAIN_n'],192)
            self.assertEqual(row['metrics']['joint_dual_action']['local_delta']['n'],64)
            self.assertEqual(row['metrics']['joint_dual_action']['exact_context']['coverage'],0.)
            self.assertTrue(row['counterfactual_forecast_identical'])
        self.assertFalse(result['claims']['general_problem_solving'])
        self.assertFalse(result['claims']['model_promotion'])
