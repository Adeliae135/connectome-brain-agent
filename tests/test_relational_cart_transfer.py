"""Small fixtures and full-screen integrity checks on fabricated cart scenes."""
import unittest
from itertools import permutations

from evaluation import relational_cart_transfer as t


class CartTransferTests(unittest.TestCase):
    def test_examples_cover_four_candidate_cells_and_partial_abstains(self):
        rows = t.demonstrations()
        learned = dict(t.train(rows))
        self.assertEqual(learned, {(True, True): True, (True, False): False,
                                   (False, True): False, (False, False): False})
        self.assertNotIn((True, True), dict(t.train(rows[:-1])))
        self.assertEqual(t.train(reversed(rows)), t.train(rows))

    def test_conflict_and_unmodeled_effect_are_refused(self):
        rows = t.demonstrations()
        layout, state, act, obs = rows[-1]
        with self.assertRaises(ValueError):
            t.train(rows + ((layout, state, act, state),))
        with self.assertRaises(ValueError):
            t.train(((layout, state, act, tuple(reversed(obs))),))

    def test_disjoint_held_alphabets_and_exhaustive_counts(self):
        seen = set(t.demonstrations()[0][0].nodes)
        for layout in t.held_layouts().values():
            self.assertFalse(seen.intersection(layout.nodes))
            seen.update(layout.nodes)
        # 4*3 distinct states on cycle, 5*4 on each remaining map.
        self.assertEqual(sum(len(tuple(permutations(m.nodes, 2))) *
                             (len(tuple(permutations(m.nodes, 2))) - 1)
                             for m in t.held_layouts().values()), 892)

    def test_oracle_path_preserves_order_but_cycle_allows_cart_swap(self):
        path = t.Layout(tuple("abc"), ("ab", "bc"))
        self.assertEqual(t.true_distances(path, ("a", "b")),
                         {("a", "b"): 0, ("a", "c"): 1, ("b", "c"): 2})
        cycle = t.held_layouts()["cycle"]
        dist = t.true_distances(cycle, ("A", "B"))
        self.assertEqual(len(dist), 12)
        self.assertEqual(dist[("B", "A")], 4)

    def test_illegal_first_step_is_not_fixed_during_rollout(self):
        cycle = t.held_layouts()["cycle"]
        self.assertIsNone(t.execute(cycle, ("A", "B"), [(0, "B"), (1, "C")]))
        self.assertIsNone(t.execute(cycle, ("A", "B"), [(0, "C")]))

    def test_oracle_distances_invariant_to_cart_and_node_renaming(self):
        star = t.held_layouts()["star"]
        renamed = dict(zip(star.nodes, reversed(star.nodes)))
        alt = t.Layout(tuple(renamed[n] for n in star.nodes),
                       tuple((renamed[a], renamed[b]) for a, b in star.links))
        def transform(state):
            return (renamed[state[1]], renamed[state[0]])
        for start in permutations(star.nodes, 2):
            self.assertEqual(t.true_distances(alt, transform(start)),
                             {transform(k): v for k, v in
                              t.true_distances(star, start).items()})

    def test_rule_matches_hand_stated_oracle_for_every_held_action(self):
        rows = t.demonstrations()
        frozen = dict(t.train(rows))
        for layout in t.held_layouts().values():
            for state in permutations(layout.nodes, 2):
                learned = dict(t.proposed_edges(layout, state, "trained", frozen, rows))
                self.assertEqual(learned, dict(t.oracle_moves(layout, state)))

    def test_full_suite_metrics_and_counterexample(self):
        out = t.run()
        for modes in out["held"].values():
            row = modes["trained"]
            self.assertEqual(row["solved"], row["reachable"])
            self.assertEqual(row["shortest"], row["solved"])
            self.assertEqual(row["declined_unreachable"], row["unreachable"])
            self.assertEqual(row["illegal_plan"], 0)
            self.assertEqual(modes["three_demo"]["solved"], 0)
            self.assertEqual(modes["exact_replay"]["solved"], 0)
        path = out["held"]["path"]["trained"]
        self.assertEqual((path["reachable"], path["unreachable"]), (180, 200))
        self.assertGreater(out["unannounced_closed_edge"]["illegal_plan"], 0)
        self.assertLess(out["unannounced_closed_edge"]["solved"],
                        out["unannounced_closed_edge"]["reachable"])


if __name__ == "__main__":
    unittest.main()
