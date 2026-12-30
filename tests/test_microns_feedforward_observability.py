"""Fabricated matrix tests plus a hashed public aggregate guard."""
from itertools import product
from pathlib import Path
import unittest
from unittest.mock import patch

from data.empirical.microns.feedforward_observability import (
    Direction, audit_receipt, required_directions, summarize_templates,
)


class TestTemplateObservability(unittest.TestCase):
    def test_three_unknown_vertices_are_not_an_empty_graph(self):
        states = dict.fromkeys(required_directions(3), Direction.UNKNOWN)
        result = summarize_templates(3, states)
        self.assertEqual(result, {
            "templates": 6,
            "confirmed_by_available_receipts": 0,
            "ruled_out_by_qualified_queries": 0,
            "unresolved": 6,
            "completion_count_interval": (0, 6),
        })

    def test_non_induced_confirmation_even_when_reverse_edges_unknown(self):
        states = dict.fromkeys(required_directions(3), Direction.UNKNOWN)
        for pair in ((0, 1), (1, 2), (0, 2)):
            states[pair] = Direction.POSITIVE
        result = summarize_templates(3, states)
        self.assertEqual(result["confirmed_by_available_receipts"], 1)
        self.assertEqual(result["completion_count_interval"], (1, 6))
        states[0, 2] = Direction.NO_POSITIVE
        result = summarize_templates(3, states)
        self.assertEqual(result["confirmed_by_available_receipts"], 0)
        self.assertEqual(result["ruled_out_by_qualified_queries"], 3)
        self.assertEqual(result["completion_count_interval"], (0, 3))

    def test_all_729_tri_state_assignments_against_binary_completions(self):
        pairs = required_directions(3)
        for values in product(Direction, repeat=len(pairs)):
            states = dict(zip(pairs, values))
            known = {p for p, s in states.items() if s is Direction.POSITIVE}
            unknown = tuple(p for p, s in states.items() if s is Direction.UNKNOWN)
            all_counts = []
            for choices in product((False, True), repeat=len(unknown)):
                present = known | {p for p, yes in zip(unknown, choices) if yes}
                # Independent triangle enumeration using edge-pair joins.
                actual = sum(
                    a != c and b == b2 and (a, c) in present
                    for a, b in present for b2, c in present
                )
                all_counts.append(actual)
            result = summarize_templates(3, states)
            self.assertEqual(result["completion_count_interval"],
                             (min(all_counts), max(all_counts)))

    def test_refuses_implicit_missing_or_wrong_scope(self):
        valid = dict.fromkeys(required_directions(3), Direction.UNKNOWN)
        cases = [
            (3, {k: v for k, v in valid.items() if k != (0, 1)}),
            (3, {**valid, (0, 0): Direction.POSITIVE}),
            (3, {**valid, (3, 0): Direction.UNKNOWN}),
            (3, {**valid, (0, 1): "unqualified_or_unobserved"}),
            (3, {**{k: v for k, v in valid.items() if k != (1, 0)},
                 (True, 0): Direction.UNKNOWN}),
            (True, valid),
            (7, valid),
        ]
        for count, states in cases:
            with self.subTest(count=count, states=states), self.assertRaises(ValueError):
                summarize_templates(count, states)


class TestCurrentPublicGap(unittest.TestCase):
    def test_actual_aggregate_has_no_structural_motif_count(self):
        result = audit_receipt(Path(__file__).resolve().parents[1])
        self.assertEqual(result["qualified_direction_receipts"], 0)
        self.assertEqual(result["unqualified_direction_receipts"], 30)
        self.assertIsNone(result["observed_positive_edge_count"])
        self.assertIsNone(result["observed_absent_edge_count"])
        self.assertIsNone(result["actual_biological_motif_count"])
        self.assertFalse(result["source_circuit_promoted"])
        self.assertEqual(result["motif_observability"], {
            "templates": 120,
            "confirmed_by_available_receipts": 0,
            "ruled_out_by_qualified_queries": 0,
            "unresolved": 120,
            "completion_count_interval": (0, 120),
        })

    def test_changed_receipt_refused(self):
        with patch.object(Path, "read_bytes", return_value=b'{}'):
            with self.assertRaisesRegex(ValueError, "receipt pin mismatch"):
                audit_receipt(Path("."))


if __name__ == "__main__":
    unittest.main()
