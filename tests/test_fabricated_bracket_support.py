import itertools
import unittest
from data.empirical.human_patchseq.fabricated_bracket_support import Bound, FabricatedGrid, execute_actual, support_bound


def grid(start=0, step=1, n=5):
    return FabricatedGrid("fabricated/validation", start, step, n)


def bound(g, spans, r, mode="closed"):
    return support_bound(g, spans, radius=r, edge=mode)


class FabricatedBoundTests(unittest.TestCase):
    def test_edge_radius_zero_and_duplicates(self):
        g = grid()
        self.assertEqual(bound(g, ((2, 2),) * 2, 0), Bound(1, 4, 5, "inconclusive"))
        self.assertEqual(bound(g, ((2, 2),), 0, "open"), Bound(0, 5, 5, "inconclusive"))
        self.assertEqual(bound(g, ((2, 2),), 2), Bound(5, 0, 5, "half_support_impossible"))
        self.assertEqual(bound(g, ((2, 2),), 2, "open"), Bound(3, 2, 5, "half_support_impossible"))

    def test_clipping_offset_step_and_order(self):
        g = grid(-4, 3, 5)  # -4, -1, 2, 5, 8
        spans = ((-8, -7), (1, 3), (7, 10))
        # The cores are [-11,-4], [-1,5], [6,11]: all five grid points.
        self.assertEqual(bound(g, spans, 4), Bound(5, 0, 5, "half_support_impossible"))
        self.assertEqual(bound(g, spans, 4), bound(g, tuple(reversed(spans)), 4))
        self.assertEqual(bound(g, (), 4), Bound(0, 5, 5, "inconclusive"))

    def test_threshold_equality_odd_and_half_open_window(self):
        self.assertEqual(bound(grid(n=4), ((0,0),), 1), Bound(2, 2, 4, "inconclusive"))
        self.assertEqual(bound(grid(n=5), ((1,1),), 1).finding, "half_support_impossible")
        self.assertEqual(bound(grid(n=5), ((5,5),), 0).certainly_excluded, 0)
        self.assertEqual(bound(grid(n=5), ((5,5),), 1).certainly_excluded, 1)

    def test_outward_dilation_can_make_a_false_veto(self):
        g = grid()
        # Event in [0,4]. Outward envelope covers all five; at e=0 three survive.
        self.assertEqual(bound(g, ((0,4),), 1), Bound(0,5,5,"inconclusive"))

    def test_conservative_not_complete(self):
        # Every real choice in [1,2] excludes >=3 of 4 with radius 2,
        # but its certain core [0,3] excludes all 4. Use a wider [0,3]
        # instead: cores [1,2] exclude two, whereas minimum true loss is three.
        self.assertEqual(bound(grid(n=4), ((0,3),), 2), Bound(2,2,4,"inconclusive"))
        for e2 in range(7):
            self.assertLess(sum(abs(2*t - e2) > 4 for t in range(4)), 2)

    def test_exhaustive_pair_oracle_with_continuous_half_tick_samples(self):
        g = grid()
        spans = list(itertools.combinations_with_replacement(range(-2,7), 2))
        # 45 intervals squared, two edge conventions. Independent oracle:
        # direct endpoint distances for certain exclusion, every half-tick
        # realization for the support bound (proof for all reals in docs).
        totals = {"cases": 0, "point_pairs": 0, "impossible": 0, "loose": 0}
        for mode in ("closed","open"):
            hit = (lambda t,e: abs(2*t-e) <= 4) if mode == "closed" else (lambda t,e: abs(2*t-e) < 4)
            masks = {e: sum((1 << t) for t in range(5) if hit(t,e)) for e in range(-4,13)}
            for a,b in itertools.product(spans,repeat=2):
                result = bound(g, (a,b), 2, mode)
                excluded = sum(any(hit(t, 2*s[0]) and hit(t, 2*s[1]) for s in (a,b)) for t in range(5))
                self.assertEqual(result.certainly_excluded, excluded)
                max_retained = -1
                for u,v in itertools.product(range(2*a[0],2*a[1]+1), range(2*b[0],2*b[1]+1)):
                    retained = 5-(masks[u] | masks[v]).bit_count()
                    max_retained = max(max_retained, retained)
                    totals["point_pairs"] += 1
                self.assertLessEqual(max_retained,result.retained_upper_bound)
                if result.finding == "half_support_impossible":
                    self.assertLess(2*max_retained, 5)
                    totals["impossible"] += 1
                if max_retained < result.retained_upper_bound:
                    totals["loose"] += 1
                totals["cases"] += 1
        self.assertEqual(totals["cases"],4050)
        self.assertGreater(totals["loose"],0)
        print("ORACLE", totals)

    def test_refusals_and_large_grid(self):
        with self.assertRaises(RuntimeError):
            execute_actual()
        for g,sp,r,edge in [(FabricatedGrid("actual",0,1,5),(),1,"closed"),
                (grid(step=0),(),1,"closed"), (grid(n=0),(),1,"closed"),
                (grid(start=True),(),1,"closed"),(grid(),((5,4),),1,"open"),
                (grid(),((True,4),),1,"open"),(grid(),((0,4),),True,"closed"),
                (grid(),[],1,"closed"),(grid(),(),1,"unspecified")]:
            with self.subTest(), self.assertRaises(ValueError):
                bound(g,sp,r,edge)
        self.assertEqual(bound(grid(n=10**12), ((0,2),),2).certainly_excluded,3)


if __name__ == "__main__":
    unittest.main()
