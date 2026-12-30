"""Mechanism fixtures and once-produced report invariants."""

import unittest

if __package__:
    from .fresh_panel import Affine, classify, consensus, primitive_tables
    from .fresh_grid import TRAIN, HELD, NAMES, enter_observation, ground_truth, learners, plan, step, tasks
else:
    from fresh_panel import Affine, classify, consensus, primitive_tables
    from fresh_grid import TRAIN, HELD, NAMES, enter_observation, ground_truth, learners, plan, step, tasks


class Fixtures(unittest.TestCase):
    def test_affine_against_all_scalar_functions(self):
        # For two inputs, enumerate every possible affine scalar function and
        # independently compare its unanimous outputs with the span predictor.
        funcs = [tuple(((a & x).bit_count() % 2) ^ b for x in range(4))
                 for a in range(4) for b in (0, 1)]
        for obs in ([], [(0, 1)], [(1, 1), (2, 0)],
                    [(0, 1), (1, 0), (2, 0)], [(1, 1), (1, 0)],
                    [(0, 0), (1, 0), (2, 0), (3, 1)]):
            fit = Affine(2, obs)
            possible = [f for f in funcs if all(f[x] == y for x, y in obs)]
            self.assertEqual(fit.consistent, bool(possible))
            for x in range(4):
                self.assertEqual(fit(x), consensus(possible, x))

    def test_incomplete_vector_span(self):
        s = Affine(3, [(0, 6), (1, 7), (2, 4)])
        self.assertEqual(len(s.rows), 3)
        self.assertEqual(s(3), 5)
        self.assertIsNone(s(4))

    def test_wirings_bijective_and_affine(self):
        for t in primitive_tables():
            self.assertEqual(set(t), set(range(512)))
            aff = Affine(9, [(x, t[x]) for x in [0] + [1 << i for i in range(9)]])
            self.assertEqual(len(aff.rows), 10)
            self.assertEqual(tuple(aff(x) for x in range(512)), t)

    def test_abstention_is_not_a_win(self):
        self.assertEqual(classify([None, 0, 1], [1, 0, 0]),
                         {"correct": 1, "wrong": 1, "abstain": 1, "n": 3})
        self.assertIsNone(consensus([], 0))
        self.assertIsNone(consensus([(1,), (0,)], 0))
        self.assertEqual(consensus([(0,), (0,)], 0), 0)

    def test_board_transitions_and_choke(self):
        self.assertEqual(len(set(TRAIN + HELD)), 6)
        for i, b in enumerate(HELD):
            ax, ay = b[4]
            self.assertEqual(step(b, (ax, ay, 0), "toggle", lambda *_: 0), (ax, ay, 1))
            bx, by = b[5]
            self.assertEqual(step(b, (bx, by, 0), "toggle", lambda *_: 0), (bx, by, 2))
            self.assertIsNone(enter_observation(b, 3, lambda *_: None))
            self.assertEqual(enter_observation(b, 3, lambda *_: 1), 1)
            self.assertEqual(enter_observation(b, 3, lambda *_: 0), 0)
            for s, g in tasks(i, b):
                self.assertIsNone(plan(b, s, g, lambda *_: 0))
                self.assertIsNone(plan(b, s, g, lambda *_: None))
                self.assertGreaterEqual(len(plan(b, s, g, lambda *_: 1)), 5)

    def test_matched_information_full_table_and_mismatch(self):
        b0, b1 = TRAIN
        for n in NAMES:
            obs = [(m, int(ground_truth(n, b, m))) for b in (b0, b1) for m in range(4)]
            fitted = learners(obs)
            for b in HELD:
                for m in range(4):
                    g = fitted["table"](b, m)
                    if n == "layout_parity":
                        self.assertIsNone(g)
                    else:
                        self.assertEqual(g, ground_truth(n, b, m))


class ResultChecks(unittest.TestCase):
    report = None

    def test_world_populations_and_lock(self):
        a = self.report["panel"]
        self.assertEqual(len(a["worlds"]), 4)
        self.assertGreaterEqual(a["new_at_depth"][4], 4)
        self.assertEqual(len({w["id"] for w in a["worlds"]}), 4)
        for w in a["worlds"]:
            self.assertTrue(set(w["train32"]).isdisjoint(w["held64"]))
            self.assertEqual([r["k"] for r in w["budgets"]], [0, 1, 4, 8, 10, 16, 32])
            ranks = [r["rank"] for r in w["budgets"]]
            self.assertEqual(sorted(ranks), ranks)

    def test_panel_scoring_and_safe_partial_predictions(self):
        for w in self.report["panel"]["worlds"]:
            for r in w["budgets"]:
                self.assertGreaterEqual(r["consistent4"], 1)
                self.assertLessEqual(r["rank"], min(10, r["k"]))
                for v in r["scores"].values():
                    self.assertEqual(v["correct"] + v["wrong"] + v["abstain"], 64)
                for arm in ("depth4", "affine"):
                    self.assertEqual(r["scores"][arm]["wrong"], 0)
                self.assertEqual(r["scores"]["nearest"]["correct"], 0)
                self.assertEqual(r["scores"]["exact"]["abstain"], 64)
                if r["rank"] == 10:
                    self.assertEqual(r["scores"]["affine"]["correct"], 64)

    def test_grid_counts_controls_and_no_held_update(self):
        b = self.report["grid"]
        self.assertEqual([w["id"] for w in b["worlds"]], list(NAMES))
        self.assertEqual([len(q) for q in b["held_tasks"]], [4] * 4)
        for world in b["worlds"]:
            for row in world["budgets"]:
                self.assertEqual(row["train_actions"], 2 * row["unique_masks"])
                for arm in row["arms"].values():
                    t, p = arm["transition"], arm["navigation"]
                    self.assertEqual(t["correct"] + t["wrong"] + t["abstain"], 16)
                    self.assertEqual(p["success"] + p["failure"] + p["abstain"], 16)
                self.assertEqual(row["arms"]["oracle"]["transition"]["correct"], 16)
                self.assertEqual(row["arms"]["oracle"]["navigation"]["success"], 16)


def run_checks(report):
    ResultChecks.report = report
    result = unittest.TestResult()
    for cls in (Fixtures, ResultChecks):
        unittest.defaultTestLoader.loadTestsFromTestCase(cls).run(result)
    return {"tests_run": result.testsRun,
            "success": result.wasSuccessful(),
            "errors": [(str(t), msg) for t, msg in result.errors + result.failures]}
