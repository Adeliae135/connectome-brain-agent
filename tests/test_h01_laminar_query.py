"""Exhaustive public-aggregate projection query tests; no raw or runtime."""
import json
from pathlib import Path
import unittest
from unittest.mock import patch

from data.microconnectome import h01_laminar_quotient as quotient
from data.microconnectome import h01_laminar_query as query


ROOT = Path(__file__).resolve().parents[1]
SOURCE_LABELS = ("L1", "L2", "L3", "L4", "L5", "L6")
SCHEMA_LABELS = ("L1", "L2/3", "L4", "L5", "L6")
SCHEMA_GROUPS = ((0,), (1, 2), (3,), (4,), (5,))


def get(fold, resolution, pre, post):
    return query.query_verified(ROOT, fold=fold, resolution=resolution,
                                pre_layer=pre, post_layer=post)


class VerifiedLaminarQueryTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.report = json.loads((ROOT / quotient.LAYER_REPORT).read_bytes())
        cls.quotient_report = json.loads(
            (ROOT / "data/empirical/h01/h01_laminar_evidence_quotient.json").read_bytes()
        )
        cls.ledgers, _ = quotient.build_verified(ROOT)

    def test_every_directed_bin_matches_independent_reference(self):
        checked = 0
        for fold in ("A", "B"):
            original = self.report["folds"][fold]
            source_dirs = original["directions_matrix_pre_rows_post_columns_L1_to_L6"]
            source_records = original["records_matrix_pre_rows_post_columns_L1_to_L6"]
            segments = original["segments_by_source_soma_layer_L1_to_L6"]
            archived_quotient = next(x for x in self.quotient_report["folds"] if x["fold"] == fold)
            totals = {}
            for resolution, labels, groups in (
                ("source", SOURCE_LABELS, tuple((i,) for i in range(6))),
                ("schema", SCHEMA_LABELS, SCHEMA_GROUPS),
            ):
                direction_total = record_total = 0
                for i, pre in enumerate(labels):
                    for j, post in enumerate(labels):
                        with self.subTest(fold=fold, resolution=resolution, pre=pre, post=post):
                            result = get(fold, resolution, pre, post)
                            pair = (sum(source_dirs[k][l] for k in groups[i] for l in groups[j]),
                                    sum(source_records[k][l] for k in groups[i] for l in groups[j]))
                            self.assertEqual((result["directed_segment_pairs"],
                                              result["site_pair_annotation_records"]), pair)
                            self.assertEqual((result["fold"], result["resolution"],
                                              result["pre_soma_layer"], result["post_soma_layer"]),
                                             (fold, resolution, pre, post))
                            self.assertEqual(result["pre_layer_participating_segments"],
                                             sum(segments[k] for k in groups[i]))
                            self.assertEqual(result["post_layer_participating_segments"],
                                             sum(segments[l] for l in groups[j]))
                            expected_fine = [
                                (SOURCE_LABELS[k], SOURCE_LABELS[l],
                                 source_dirs[k][l], source_records[k][l])
                                for k in groups[i] for l in groups[j]
                            ]
                            self.assertEqual([
                                (x["pre_source_soma_layer"], x["post_source_soma_layer"],
                                 x["directed_segment_pairs"], x["site_pair_annotation_records"])
                                for x in result["fine_bin_contributions"]
                            ], expected_fine)
                            kind = "fine" if resolution == "source" else "coarse"
                            self.assertEqual(pair, (archived_quotient[kind+"_directions"][i][j],
                                                    archived_quotient[kind+"_records"][i][j]))
                            expected_status = (
                                "observed_in_fold_aggregate" if pair[0] else
                                "unrepresented_endpoint_layer" if not (
                                    sum(segments[k] for k in groups[i]) and
                                    sum(segments[l] for l in groups[j])
                                ) else "unobserved_in_fold_aggregate"
                            )
                            self.assertEqual(result["status"], expected_status)
                            ref = result["schema_evidence_reference"]
                            if resolution == "schema" and pair[0]:
                                ledger = next(x for x in self.ledgers if x.fold == fold)
                                edge = next(e for e in ledger.evidence_spec.connections
                                            if e.pre_population_id == f"h01-{fold}-{pre}"
                                            and e.post_population_id == f"h01-{fold}-{post}")
                                self.assertEqual(ref["connection_id"], edge.connection_id)
                                self.assertEqual(ref["evidence_record_id"], edge.evidence[0].record_id)
                                self.assertEqual(ref["evidence_class"], "derived")
                                self.assertIs(ref["evidence_only"], True)
                            else:
                                self.assertIsNone(ref)
                            self.assertTrue(all(v is None for k, v in result["physiology"].items()
                                                if k != "presynaptic_polarity"))
                            self.assertEqual(result["physiology"]["presynaptic_polarity"], "unknown")
                            self.assertEqual(
                                {k: v for k, v in result["qualification"].items() if v},
                                {"structural_aggregate_only": True})
                            direction_total += pair[0]
                            record_total += pair[1]
                            checked += 1
                totals[resolution] = (direction_total, record_total)
            known = original["layer_coverage"]["both_known"]
            self.assertEqual(totals["source"], (known["directions"], known["records"]))
            self.assertEqual(totals["schema"], totals["source"])
        self.assertEqual(checked, 2 * (36 + 25))

    def test_direction_fold_and_fine_to_coarse_are_never_interchangeable(self):
        pairs = [
            ("A", "source", "L2", "L3", (31, 32)),
            ("A", "source", "L3", "L2", (11, 11)),
            ("B", "source", "L2", "L3", (28, 28)),
            ("A", "schema", "L2/3", "L2/3", (167, 171)),
            ("B", "schema", "L2/3", "L2/3", (163, 164)),
            ("B", "schema", "L2/3", "L4", (10, 10)),
        ]
        for fold, resolution, pre, post, expected in pairs:
            r = get(fold, resolution, pre, post)
            self.assertEqual((r["directed_segment_pairs"], r["site_pair_annotation_records"]),
                             expected)
        merged = get("A", "schema", "L2/3", "L2/3")
        self.assertEqual(len(merged["fine_bin_contributions"]), 4)
        self.assertIn("do not imply neuronal self-loops", merged["boundary"])
        self.assertIn("do not prove neuron-level reciprocity", merged["boundary"])

    def test_zero_with_endpoints_is_distinct_from_unrepresented_layer(self):
        zero = get("B", "source", "L2", "L4")
        missing = get("B", "source", "L1", "L4")
        for r in (zero, missing):
            self.assertEqual((r["directed_segment_pairs"], r["site_pair_annotation_records"]), (0, 0))
            self.assertIsNone(r["schema_evidence_reference"])
            self.assertIs(r["qualification"]["absence_in_zero_bins_established"], False)
        self.assertEqual(zero["status"], "unobserved_in_fold_aggregate")
        self.assertEqual(missing["status"], "unrepresented_endpoint_layer")
        self.assertGreater(zero["pre_layer_participating_segments"], 0)
        self.assertEqual(missing["pre_layer_participating_segments"], 0)
        # A zero fine bin stays zero even when a sibling source layer makes
        # the coarsened schema bin positive.
        self.assertEqual(get("B", "schema", "L2/3", "L4")["status"],
                         "observed_in_fold_aggregate")

    def test_unknown_coverage_and_provenance_remain_fold_context_only(self):
        for fold, expected in (("A", (281, 291, 13, 13)), ("B", (262, 263, 6, 6))):
            r = get(fold, "source", "L2", "L3")
            ctx = r["within_fold_context"]
            self.assertEqual((ctx["directed_segment_pairs"], ctx["site_pair_annotation_records"],
                              ctx["unlocalized_directed_segment_pairs"],
                              ctx["unlocalized_site_pair_annotation_records"]), expected)
            original = self.report["folds"][fold]
            self.assertEqual(ctx["unassigned_layer_segments"],
                             original["segments_without_single_source_soma_layer"])
            for key, values in ctx["layer_coverage"].items():
                self.assertEqual(values, {
                    "directed_segment_pairs": original["layer_coverage"][key]["directions"],
                    "site_pair_annotation_records": original["layer_coverage"][key]["records"],
                })
            self.assertIs(r["qualification"]["unlocalized_counts_assigned_to_bin"], False)
            self.assertEqual(r["source_provenance"]["relative_path"], quotient.LAYER_REPORT)
            self.assertEqual(r["source_provenance"]["sha256"], quotient.LAYER_SHA)
            self.assertEqual(r["source_provenance"]["git_blob"], quotient.PINS[0][1])

    def test_invalid_axes_and_source_failure_do_not_fall_back(self):
        invalid = (("A+B", "source", "L2", "L3"), ("a", "source", "L2", "L3"),
                   ("A", "combined", "L2", "L3"), ("A", "source", "L2/3", "L4"),
                   ("A", "schema", "L2", "L4"), ("A", "source", "unknown", "L4"))
        with patch.object(quotient, "build_verified") as loader:
            for args in invalid:
                with self.assertRaises(quotient.Refusal):
                    get(*args)
            loader.assert_not_called()
        with patch.object(quotient, "build_verified", side_effect=quotient.Refusal("source Git blob mismatch")):
            with self.assertRaisesRegex(quotient.Refusal, "source Git blob mismatch"):
                get("A", "source", "L2", "L3")

    def test_returned_report_is_detached_from_verified_evidence(self):
        first = get("A", "schema", "L2/3", "L2/3")
        first["fine_bin_contributions"][0]["directed_segment_pairs"] = 999
        first["within_fold_context"]["layer_coverage"]["both_known"]["directed_segment_pairs"] = 999
        first["physiology"]["weight_nS"] = 1.0
        fresh = get("A", "schema", "L2/3", "L2/3")
        self.assertEqual(fresh["fine_bin_contributions"][0]["directed_segment_pairs"], 85)
        self.assertEqual(fresh["within_fold_context"]["layer_coverage"]["both_known"]["directed_segment_pairs"], 268)
        self.assertIsNone(fresh["physiology"]["weight_nS"])


if __name__ == "__main__":
    unittest.main()
