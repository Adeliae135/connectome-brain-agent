"""Tests on invented labels and support sets only; no source data or network."""
import unittest
from fractions import Fraction
from itertools import combinations, product
from random import Random
from statistics import median

from evaluation.enigma_regional_topology import summarize_support


def inputs(c, s, present):
    names = ([f"L_c{i}" for i in range(c)] + [f"R_c{i}" for i in range(c)]
             + [f"Ls{i}" for i in range(s)] + [f"Rs{i}" for i in range(s)])
    return [[(min(i, j), max(i, j)) in present for j in range(len(names))]
            for i in range(len(names))], names


def edge_set_oracle(present, c, s, dc, ds):
    # Work on whole sets of unordered edge slots, not lexicographic orbit representatives.
    partners = {}
    for off, count, shift in ((0, c, dc), (2*c, s, ds)):
        for index in range(count):
            left, right = off + index, off + count + (index + shift) % count
            partners[left], partners[right] = right, left
    slots = set(combinations(range(2*(c+s)), 2))
    fixed = {(i, j) for i, j in slots if partners[i] == j}
    pos = present - fixed
    mapped = {tuple(sorted((partners[i], partners[j]))) for i, j in pos}
    both = len(pos & mapped)//2
    discord = len(pos ^ mapped)//2
    zero = len(slots - fixed - pos - mapped)//2
    union = both + discord
    return {
        "both_positive": both, "discordant": discord, "both_zero": zero,
        "excluded_fixed_positive_pairs": len(fixed & present),
        "support_jaccard_fraction": Fraction(both, union) if union else None,
        "agreement_fraction": Fraction(both+zero, (len(slots)-len(fixed))//2),
    }


class RegionalTopologyTests(unittest.TestCase):
    def evaluate(self, c, s, present):
        graph, names = inputs(c, s, present)
        return summarize_support(graph, names, c, s)

    def against_set_oracle(self, c, s, present):
        out = self.evaluate(c, s, present)
        observed = out["exact_label_mirror"]
        comparison = out["cyclic_shift_controls"]
        actual = edge_set_oracle(present, c, s, 0, 0)
        controls = [edge_set_oracle(present, c, s, a, b)
                    for a, b in product(range(c), range(s)) if (a, b) != (0, 0)]
        self.assertEqual(comparison["enumerated"], len(controls))
        self.assertEqual(observed["fixed_mirrored_pairs_excluded"], c+s)
        self.assertEqual(observed["nontrivial_orbits"], (c+s)*(c+s-1))
        for key, value in actual.items():
            got = observed[key]
            self.assertEqual(Fraction(*got) if isinstance(got, list) else got, value)
            summary = comparison["summaries"][key]
            vals = [x[key] for x in controls if x[key] is not None]
            self.assertEqual(summary["defined"], len(vals))
            self.assertEqual(summary["undefined"], len(controls)-len(vals))
            for k, fn in (("min", min), ("median", median), ("max", max)):
                self.assertEqual(summary[k], float(fn(vals)) if vals else None)
            expected = ((sum(v < value for v in vals), sum(v == value for v in vals),
                         sum(v > value for v in vals)) if vals and value is not None
                        else (None, None, None))
            self.assertEqual(tuple(summary[k] for k in
                                   ("strictly_below_observed", "equal_observed", "strictly_above_observed")),
                             expected)
        return out["structural"]

    def test_all_four_node_support_graphs(self):
        slots = list(combinations(range(4), 2))
        for mask in range(1 << len(slots)):
            self.against_set_oracle(1, 1, {v for k, v in enumerate(slots) if (mask >> k) & 1})

    def test_seeded_nontrivial_controls_and_structural_totals(self):
        rng = Random(731)
        c, s = 3, 2
        n = 2*(c+s)
        groups = ["LC"]*c + ["RC"]*c + ["LS"]*s + ["RS"]*s
        for _ in range(32):
            present = {p for p in combinations(range(n), 2) if rng.randrange(4) == 0}
            result = self.against_set_oracle(c, s, present)
            self.assertEqual(len(result["block_edges"]), 10)
            slots = set(combinations(range(n), 2))
            for row in result["block_edges"]:
                a, b = row["blocks"]
                cells = {(i, j) for i, j in slots if (groups[i], groups[j]) == (a, b)}
                self.assertEqual((row["positive_pairs"], row["possible_pairs"]),
                                 (len(cells & present), len(cells)))
            within = sum(groups[i][0] == groups[j][0] for i, j in present)
            cc = sum(groups[i][1] == groups[j][1] == "C" for i, j in present)
            ss = sum(groups[i][1] == groups[j][1] == "S" for i, j in present)
            self.assertEqual(result["hemisphere_edges"], {"within": within, "between": len(present)-within})
            self.assertEqual(result["tissue_edges"], {"cortex_cortex": cc, "subcortex_subcortex": ss,
                                                       "cortex_subcortex": len(present)-cc-ss})
            # Connectivity via edge-based merging, independent of the implementation's DFS.
            clusters = [{i} for i in range(n)]
            for i, j in present:
                a, b = next(x for x in clusters if i in x), next(x for x in clusters if j in x)
                if a != b:
                    clusters.remove(b)
                    a.update(b)
            self.assertEqual(result["components"]["sizes"], sorted(map(len, clusters), reverse=True))
            degrees = [sum(i in p for p in present) for i in range(n)]
            self.assertEqual(result["degree_all"]["median"], median(degrees))
            self.assertEqual(result["degree_all"]["sum"], 2*len(present))
            for label in groups:
                sub = [d for d, g in zip(degrees, groups) if g == label]
                summary = result["degree_by_partition"][label]
                self.assertEqual((summary["min"], summary["max"], summary["mean"]),
                                 (min(sub), max(sub), sum(sub)/len(sub)))

    def test_fixed_only_and_undefined_observed_with_defined_control(self):
        # Two positive homolog pairs are invariant only for the unshifted pairing.
        out = self.evaluate(2, 1, {(0, 2), (1, 3)})
        obs = out["exact_label_mirror"]
        self.assertIsNone(obs["support_jaccard_fraction"])
        self.assertEqual(obs["agreement_fraction"], [6, 6])
        summ = out["cyclic_shift_controls"]["summaries"]["support_jaccard_fraction"]
        self.assertEqual((summ["defined"], summ["min"], summ["equal_observed"]), (1, 1, None))

    def test_empty_clique_and_caps(self):
        for edges in (set(), set(combinations(range(8), 2))):
            self.against_set_oracle(2, 2, edges)
        for c, s in ((35, 1), (1, 8), (0, 1), (1, 0), (True, 1), (1, 1.0)):
            with self.assertRaises(ValueError):
                summarize_support([], [], c, s)

    def test_invalid_matrix_and_labels_rejected(self):
        g, names = inputs(1, 1, set())
        for bad in (names[:3], names[::-1], ["L_c", "R_z", "Ls", "Rs"],
                    ["L_", "R_", "Ls", "Rs"], ["L_x", "R_x", "L_x", "R_x"],
                    ["L_c", "R_c", "L_s", "R_s"], ["L_"+"x"*127, "R_"+"x"*127, "Ls", "Rs"]):
            with self.assertRaises(ValueError):
                summarize_support(g, bad, 1, 1)
        for bad in (g[:3], [r[:3] for r in g], [[0]*4 for _ in g]):
            with self.assertRaises(ValueError):
                summarize_support(bad, names, 1, 1)
        for i, j, x in ((0, 0, True), (0, 1, True), (0, 1, -1), (0, 1, float("nan"))):
            bad = [r.copy() for r in g]
            bad[i][j] = x
            with self.assertRaises(ValueError):
                summarize_support(bad, names, 1, 1)
