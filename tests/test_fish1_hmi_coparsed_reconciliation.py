"""Synthetic tests for same-workbook directional co-parsed pair diagnostics."""
from __future__ import annotations

import hashlib
import io
import json
import unittest
from unittest.mock import patch

from scripts import fish1_hmi_coparsed_reconciliation as r
from scripts import fish1_static_qc as qc


def contacts(*endpoints):
    return repr([(i, "0", "2", "3", "aux") for i in endpoints])


def row(i, inputs="n/a", outputs="n/a"):
    return {"Cell ID": i, "inputs": inputs, "outputs": outputs}


def fixture():
    return [
        row("1", outputs=contacts(2,2,3,4,7,10,11,"-",6.0)),
        row("2", inputs=contacts(1,1,5,6,9,12), outputs=contacts(3,3,4)),
        row("3", inputs=contacts(1,1,2,8)),
        row("4", inputs="[]", outputs="[]"),
        row("5", outputs=contacts(2)),
        row("6"),
        row("9", outputs="[(bad)]"),
        row("10", inputs="[(bad)]", outputs="[]"),
        row("11"),
        row("12", outputs=contacts(3)),
    ]


def bytes_path(data):
    class Input:
        def open(self, mode):
            assert mode == "rb"
            return io.BytesIO(data)
    return Input()


class CoParsedReconciliationTest(unittest.TestCase):
    def test_exact_accounting_and_full_denominator(self):
        rows = fixture()
        view = r.collect(rows)
        self.assertEqual(view.qc, qc.hmi_descriptive(rows))
        self.assertEqual(view.pairs["outputs"][(1,2)], 2)
        self.assertEqual(view.pairs["inputs"][(1,2)], 2)
        self.assertEqual(view.pairs["inputs"][(1,3)], 2)
        self.assertEqual(view.qc["identified_pair_overlap_between_direction_tables"], 4)
        a = r.compare_stratum(view)
        self.assertEqual(a["eligible_output_source_rows"], 6)
        self.assertEqual(a["eligible_input_target_rows"], 3)
        self.assertEqual(a["coparsed_ordered_pairs_including_self"], 18)
        self.assertEqual(a["self_ordered_pairs"], 2)
        self.assertEqual(a["ordered_pair_categories"], {
            "both_positive_equal": 2, "both_positive_unequal": 2,
            "output_positive_only": 3, "input_positive_only": 1,
            "neither_positive_observed": 10})
        self.assertEqual(a["absolute_contact_count_difference_only_both_positive"], 2)
        sums = a["multiplicity_by_category_kept_separate"]
        self.assertEqual(sums["both_positive_equal"],
                         {"output_observed_contacts": 3, "input_observed_contacts": 3})
        self.assertEqual(sums["both_positive_unequal"],
                         {"output_observed_contacts": 3, "input_observed_contacts": 3})
        self.assertEqual(sums["output_positive_only"],
                         {"output_observed_contacts": 3, "input_observed_contacts": 0})
        self.assertEqual(sums["input_positive_only"],
                         {"output_observed_contacts": 0, "input_observed_contacts": 1})

    def test_strict_stratum_and_unknowns(self):
        view = r.collect(fixture())
        a = r.compare_stratum(view, strict=True)
        self.assertEqual(a["eligible_output_source_rows"], 5)
        self.assertEqual(a["eligible_input_target_rows"], 3)
        self.assertEqual(a["coparsed_ordered_pairs_including_self"], 15)
        self.assertEqual(a["ordered_pair_categories"], {
            "both_positive_equal": 1, "both_positive_unequal": 1,
            "output_positive_only": 2, "input_positive_only": 1,
            "neither_positive_observed": 10})
        self.assertFalse(view.states["outputs"][1].strict_literal)
        self.assertEqual(view.states["outputs"][1].unknown, 1)
        self.assertEqual(view.states["outputs"][1].malformed, 1)
        self.assertTrue(view.states["inputs"][4].strict_literal)
        empty = r.collect([row(1, inputs=contacts("-"), outputs=contacts("-"))])
        self.assertEqual(r.compare_stratum(empty)["coparsed_ordered_pairs_including_self"], 1)
        self.assertEqual(r.compare_stratum(empty, strict=True)["coparsed_ordered_pairs_including_self"], 0)

    def test_counterpart_unavailable_states(self):
        view = r.collect(fixture())
        out = r.counterpart_availability(view, "outputs")
        inp = r.counterpart_availability(view, "inputs")
        self.assertEqual(out["complete"], {"positive_directed_pairs": 7,
                                           "observed_contact_multiplicity": 9})
        self.assertEqual(inp["complete"], {"positive_directed_pairs": 5,
                                           "observed_contact_multiplicity": 7})
        for name in ("missing", "malformed", "unlisted"):
            self.assertEqual(out[name], {"positive_directed_pairs": 1,
                                         "observed_contact_multiplicity": 1})
            self.assertEqual(inp[name], {"positive_directed_pairs": 1,
                                         "observed_contact_multiplicity": 1})

    def test_reverse_direction_never_matches(self):
        rows = [row("1", inputs=contacts(2), outputs=contacts(2)),
                row("2", inputs="[]", outputs="[]")]
        v = r.collect(rows)
        self.assertEqual(v.pairs["inputs"], {(2,1):1})
        self.assertEqual(v.pairs["outputs"], {(1,2):1})
        a = r.summarize(v)["all_coparsed"]
        self.assertEqual(a["both_positive_pairs"], 0)
        self.assertEqual(a["ordered_pair_categories"]["input_positive_only"], 1)
        self.assertEqual(a["ordered_pair_categories"]["output_positive_only"], 1)

    def test_exact_ids_duplicates_and_self_pairs(self):
        high = (1 << 64)-1
        v = r.collect([row(str(high), inputs=contacts(str(high)), outputs=contacts(str(high), str(high))),
                       row(1 << 53, outputs=contacts(2)),
                       row(1.0, inputs=contacts(2))])
        self.assertEqual(v.qc["workbook"]["invalid_query_rows"], 2)
        self.assertEqual(v.pairs["outputs"], {(high,high):2})
        a = r.compare_stratum(v)
        self.assertEqual(a["self_ordered_pairs"], 1)
        self.assertEqual(a["self_with_positive_observation"], 1)
        self.assertEqual(a["ordered_pair_categories"]["both_positive_unequal"], 1)
        with self.assertRaises(qc.Refusal):
            r.collect([row("1"), row(1)])

    def test_missing_never_equals_parsed_empty(self):
        v = r.collect([row(1, inputs="[]", outputs="n/a"),
                       row(2, inputs=None, outputs="[]"),
                       row(3, inputs="", outputs="[(bad)]")])
        self.assertEqual(v.states["inputs"][1].status, "complete")
        self.assertEqual(v.states["outputs"][1].status, "missing")
        self.assertEqual(v.states["inputs"][2].status, "missing")
        self.assertEqual(v.states["outputs"][2].status, "complete")
        self.assertEqual(v.states["outputs"][3].status, "malformed")
        a = r.compare_stratum(v)
        self.assertEqual(a["coparsed_ordered_pairs_including_self"], 1)
        self.assertEqual(a["ordered_pair_categories"]["neither_positive_observed"], 1)
        self.assertIn("not anatomical absence", a["absence_interpretation"])

    def test_caps(self):
        with patch.object(r, "MAX_QUERY_ROWS", 1):
            for function in (r.bounded_rows, r.collect):
                with self.assertRaises(qc.Refusal):
                    function([row(1), row(2)])
        with patch.object(r, "MAX_CONTACTS_PER_DIRECTION", 1):
            with self.assertRaises(qc.Refusal):
                r.collect([row(1, outputs=contacts(2,3))])
        v = r.collect(fixture())
        with patch.object(r, "MAX_COPARSED_ORDERED_PAIRS", 17):
            with self.assertRaises(qc.Refusal):
                r.compare_stratum(v)

    def test_aggregate_omits_rows_and_no_direction_union(self):
        v = r.collect(fixture())
        a = r.summarize(v)
        self.assertTrue(a["direction_contact_multiplicities_never_summed_or_unioned"])
        self.assertTrue(a["same_workbook_diagnostic_not_independent_replication"])
        self.assertTrue(a["output_only_model_graph_unchanged"])
        self.assertFalse(a["functional_integration_ready"])
        self.assertFalse(a["physiological_sign_delay_weight_inferred"])
        self.assertNotIn("states", a)
        self.assertNotIn("pairs", a)
        json.dumps(a, allow_nan=False)

    def test_exact_source_report_and_counter_recompute(self):
        rows = fixture()
        expected = qc.hmi_descriptive(rows)
        report = {"HMI": {"pins": qc.PINS["HMI"], "contacts": expected}}
        raw = json.dumps(report).encode()
        with patch.object(r, "REPORT_BLOB", r.git_blob(raw)), \
             patch.object(r, "REPORT_SHA256", hashlib.sha256(raw).hexdigest()), \
             patch.object(r, "read_rows", return_value=rows):
            x = r.run("synthetic", bytes_path(raw))
            self.assertTrue(x["prior_qc_counters_exact"])
            self.assertEqual(x["source_qc"], expected)
            with self.assertRaises(qc.Refusal):
                r.load_prior_report(bytes_path(raw+b"x"))
        with patch.object(r, "REPORT_BLOB", r.git_blob(raw)), \
             patch.object(r, "REPORT_SHA256", hashlib.sha256(raw).hexdigest()), \
             patch.object(r, "read_rows", return_value=rows[:-1]):
            with self.assertRaises(qc.Refusal):
                r.run("synthetic", bytes_path(raw))
        with self.assertRaises(qc.Refusal):
            r.verify_blob(b"abc\r\n", r.git_blob(b"abc\n"), hashlib.sha256(b"abc\n").hexdigest())


if __name__ == "__main__":
    unittest.main()
