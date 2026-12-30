"""Offline structural tests: exhaustive tiny graphs and a pinned aggregate."""
from itertools import permutations
from pathlib import Path
import unittest

from data.microconnectome.h01_reciprocity_bounds import audit, endpoint_caps, matrix_bounds


def labelled_graphs():
    """Exactly the 2^12 simple directed graphs on four labelled vertices."""
    edges = tuple(permutations(range(4), 2))
    for mask in range(1 << len(edges)):
        yield {edge for bit, edge in enumerate(edges) if mask & (1 << bit)}


class TestMatrixBounds(unittest.TestCase):
    def test_all_count_tables_have_exact_relaxed_extrema(self):
        labels = (0, 0, 1, 1)
        by_matrix = {}
        for edges in labelled_graphs():
            rows = [[0, 0], [0, 0]]
            for i, j in edges:
                rows[labels[i]][labels[j]] += 1
            key = tuple(map(tuple, rows))
            r = sum(i < j and (j, i) in edges for i, j in edges)
            by_matrix.setdefault(key, set()).add(r)
        self.assertEqual(len(by_matrix), 225)
        for matrix, values in by_matrix.items():
            lo, hi = matrix_bounds((2, 2), matrix)
            self.assertEqual(set(range(lo, hi + 1)), values)

    def test_positive_direction_counts_do_not_imply_reciprocity(self):
        self.assertEqual(matrix_bounds([2, 2], [[0, 1], [1, 0]]), (0, 1))
        self.assertEqual(matrix_bounds([2, 2], [[0, 3], [3, 0]]), (2, 3))
        self.assertEqual(matrix_bounds([3], [[5]]), (2, 2))
        self.assertEqual(matrix_bounds([0, 1], [[0, 0], [0, 0]]), (0, 0))

    def test_refuses_invalid_counts_shapes_and_self_only_cells(self):
        for segments, directions in (
            ([True], [[0]]), ([1], [[-1]]), ([2], [[1.0]]), ([], []),
            ([1, 2], [[0, 0]]), ([1], [[0, 0]]), ([1], [[1]]),
            ([0, 2], [[0, 0], [1, 0]]), ([1, 1], [[0, 2], [0, 0]]),
        ):
            with self.subTest(segments=segments, directions=directions):
                with self.assertRaises(ValueError):
                    matrix_bounds(segments, directions)


class TestEndpointCaps(unittest.TestCase):
    def test_known_and_unknown_coverage_against_tiny_graphs(self):
        # Vary the missing-layer partition; no isolated vertex is a participant.
        # Case k=0 or k=4 also exercises entirely unlabelled/labelled graphs.
        for edges in labelled_graphs():
            incident = {v for pair in edges for v in pair}
            for k in range(5):
                known = sum(v < k for v in incident)
                cats = [0] * 4
                for a, b in edges:
                    cats[2 * (a >= k) + (b >= k)] += 1
                cap, known_cap = endpoint_caps(known, len(incident) - known, *cats)
                mutual = {(a, b) for a, b in edges if a < b and (b, a) in edges}
                self.assertLessEqual(len(mutual), cap)
                self.assertLessEqual(sum(b < k for _, b in mutual), known_cap)

    def test_endpoint_count_limits_and_refusals(self):
        self.assertEqual(endpoint_caps(4, 0, 2, 0, 0, 0), (0, 0))
        for args in ((6, 0, 2, 0, 0, 0), (0, 3, 0, 0, 0, 1),
                     (1, 0, 1, 0, 0, 0), (2, 1, 0, 3, 0, 0),
                     (1, 1, 0, True, 0, 0), (0, 2, 0, 0, 0, -1)):
            with self.subTest(args=args), self.assertRaises(ValueError):
                endpoint_caps(*args)


class TestPinnedLedger(unittest.TestCase):
    def test_existing_release_only_no_new_raw_data(self):
        result = audit(Path(__file__).resolve().parents[1])
        self.assertEqual(set(result), {"A", "B"})
        for name, expected in {
            "A": (268, 13, (0, 118), (0, 130), 24, (0, 23)),
            "B": (256, 6, (0, 115), (0, 124), 19, (0, 18)),
        }.items():
            fold = result[name]
            self.assertEqual(tuple(fold[k] for k in (
                "both_layer_known_directions", "other_layer_coverage_directions",
                "matrix_only_fine", "matrix_only_coarse",
                "all_observed_dyads_reciprocated_at_most",
                "both_layer_known_reciprocated_dyads",
            )), expected)


if __name__ == "__main__":
    unittest.main()
