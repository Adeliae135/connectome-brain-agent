"""Fabricated unit fixtures only: importing or running these does not run either suite."""

import unittest
from unittest.mock import patch

from evaluation import fresh_panel as panel
from evaluation import fresh_grid as grid
from evaluation import run_fresh_controls as runner


class FreshRuleFixtures(unittest.TestCase):
    def test_augmented_rank_support_and_multibit_targets(self):
        # The constant term and two independent directions are identified.
        # A held third input direction cannot be identified.
        f = panel.Affine(3, [(1, 1), (2, 3), (3, 6)])
        self.assertTrue(f.consistent)
        self.assertEqual(len(f.rows), 3)
        self.assertEqual(f(0), 4)
        self.assertIsNone(f(4))
        self.assertTrue(all(f(x) is None for x in range(4, 8)))

    def test_affine_inconsistency_and_consensus(self):
        f = panel.Affine(3, [(5, 0), (5, 2)])
        self.assertFalse(f.consistent)
        self.assertIsNone(f(5))
        self.assertEqual(panel.consensus([(2, 4), (3, 4)], 1), 4)
        self.assertIsNone(panel.consensus([(2, 4), (3, 4)], 0))
        self.assertIsNone(panel.consensus([], 0))

    def test_abstention_is_not_accuracy(self):
        self.assertEqual(panel.classify([0, 1, None, 7], [0, 2, 3, 7]),
                         {"n": 4, "correct": 2, "wrong": 1, "abstain": 1})

    def test_same_observations_without_access_to_hidden_rule(self):
        arms = grid.learners([(2, 1), (2, 0), (0, 1), (0, 1)])
        b = (5, 4, 2, 3, (1, 1), (0, 3))
        self.assertIsNone(arms["table"](b, 2))
        self.assertIsNone(arms["table"](b, 1))
        self.assertEqual(arms["table"](b, 0), 1)
        self.assertIsNone(arms["affine"](b, 0))
        self.assertIsNone(arms["unary"](b, 0))

    def test_unknown_edges_refuse_and_plan_uses_prediction_only(self):
        b = (5, 4, 2, 3, (1, 1), (0, 3))
        start, goal = (0, 1, 0), (4, 0)
        with patch.object(grid, "ground_truth", side_effect=AssertionError("truth consulted")):
            self.assertIsNone(grid.plan(b, start, goal, lambda *_: None))
            p = grid.plan(b, start, goal, lambda *_: 1)
            self.assertIsNotNone(p)
            self.assertGreater(len(p), 1)
        self.assertEqual(grid.assess_plan(b, start, goal, lambda *_: 1, lambda *_: 0)[0],
                         "failure")
        self.assertEqual(grid.assess_plan(b, start, goal, lambda *_: None, lambda *_: 1)[0],
                         "abstain")

    def test_panel_and_grid_run_is_explicit_and_stubbed(self):
        # Do not call the consumed experiments from unit tests or CI. Verify
        # entry-point wiring with fabricated sentinels instead.
        with patch.object(runner, "panel_suite", return_value={"toy": "P"}) as p, \
             patch.object(runner, "grid_suite", return_value={"toy": "G"}) as g, \
             patch.object(runner, "run_checks", return_value={"success": True}) as c:
            r = runner.run()
        p.assert_called_once_with()
        g.assert_called_once_with()
        c.assert_called_once()
        self.assertEqual((r["panel"], r["grid"], r["checks"]),
                         ({"toy": "P"}, {"toy": "G"}, {"success": True}))
        raw = runner.canonical(r)
        self.assertTrue(raw.endswith(b"\n"))
        self.assertEqual(raw, runner.canonical(dict(reversed(list(r.items())))))


if __name__ == "__main__":
    unittest.main()
