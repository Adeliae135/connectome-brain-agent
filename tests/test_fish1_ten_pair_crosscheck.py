"""Synthetic tests: no network or empirical source files required."""
from collections import Counter
import hashlib
import io
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import zipfile

from scripts import fish1_ten_pair_crosscheck as t


def o(i, syn, soma):
    return {"query_neuron": str(i), "outgoing_synapses": syn, "outgoing_with_soma": soma}


def s(i, j, x="1"):
    return {"pre_neuron_id": str(i), "post_id": str(j), "bbx": x, "bby": "2", "bbz": "3"}


class TestFish1TenPairCrosscheck(unittest.TestCase):
    def test_complete_duplicate_contact_entries(self):
        p, e, c = t.outgoing_pairs([o(1, "[2 2 3]", "[2 2]"), o(4, "[]", "[]")])
        self.assertEqual(p, Counter({(1, 2): 2}))
        self.assertEqual(e, {1, 4})
        self.assertEqual(c["eligible_explicit_empty_soma_rows"], 1)
        self.assertEqual(c["eligible_soma_entries"], 2)

    def test_missing_not_empty_and_nonsubset_refused(self):
        p, e, c = t.outgoing_pairs([o(1, "2", ""), o(2, "", "3"), o(3, "4", "4 4")])
        self.assertFalse(p or e)
        self.assertEqual(c["missing_rows"], 2)
        self.assertEqual(c["non_subset_rows"], 1)
        self.assertEqual(c["eligible_rows"], 0)

    def test_truncation_malformed_and_invalid_query(self):
        p, e, c = t.outgoing_pairs([o(1, "[2 ... 3]", "2"), o(2, "3.0", "3"),
                                    o("1e2", "2", "2"), o(3, "4", "[4 ... 5]")])
        self.assertFalse(p or e)
        self.assertEqual(c["truncated_rows"], 2)
        self.assertEqual(c["malformed_rows"], 1)
        self.assertEqual(c["invalid_query_rows"], 1)

    def test_duplicate_query_fails_closed(self):
        with self.assertRaisesRegex(t.qc.Refusal, "duplicate"):
            t.outgoing_pairs([o(7, "8", ""), o(7, "8", "8")])

    def test_list_entry_cap(self):
        with patch.object(t, "MAX_TOTAL_LIST_ENTRIES", 3):
            with self.assertRaisesRegex(t.qc.Refusal, "entry cap"):
                t.outgoing_pairs([o(1, "2 2", "2 2")])

    def test_size_rows_positive_and_invalid_dimensions(self):
        p, c = t.size_pairs([s(1, 2), s(1, 2), s("1.0", 2), s(1, 0),
                             s("nan", "-1"), s(3, 2, "nan"), s(2, 2, "-0.1")])
        self.assertEqual(p, Counter({(1, 2): 2}))
        self.assertEqual(c["valid_rows"], 2)
        self.assertEqual(c["invalid_endpoint_rows"], 3)
        self.assertEqual(c["invalid_pre_rows"], 2)
        self.assertEqual(c["invalid_post_rows"], 2)
        self.assertEqual(c["invalid_both_endpoint_rows"], 1)
        self.assertEqual(c["invalid_dimension_rows"], 2)
        self.assertEqual(c["excluded_rows"], 5)

    def test_exact_uint64_no_float_coercion(self):
        a, b = 9007199254740993, 9007199254740995
        p, _, _ = t.outgoing_pairs([o(a, str(b), str(b))])
        q, _ = t.size_pairs([s(a, b), s(float(a), b), s(a, float(b))])
        self.assertEqual(p, q)
        self.assertEqual(p[(a, b)], 1)

    def test_counts_separate_and_scopes(self):
        r = t.analyze([o(1, "2 2 3 4 4", "2 2 3 4 4"), o(2, "4", ""),
                       o(3, "[]", "[]"), o(4, "1", "1")],
                      [s(1, 2), s(1, 3), s(1, 3), s(1, 4), s(1, 4),
                       s(3, 2), s(3, 9), s(2, 4), s(4, 8)])
        a = r["eligible_query_source_scope"]
        b = r["eligible_query_and_observed_target_scope"]
        self.assertEqual(a["both_positive_pairs"], 3)
        self.assertEqual(a["both_positive_equal_multiplicity_pairs"], 1)
        self.assertEqual(a["both_positive_larger_outgoing_multiplicity_pairs"], 1)
        self.assertEqual(a["both_positive_larger_size_multiplicity_pairs"], 1)
        self.assertEqual(a["outgoing_only_positive_pairs"], 1)
        self.assertEqual(a["size_only_positive_pairs"], 3)
        self.assertEqual(b["both_positive_pairs"], 3)
        self.assertEqual(b["size_only_positive_pairs"], 1)
        self.assertEqual(r["size_rows_excluded_source_not_eligible"], 1)
        self.assertEqual(r["eligible_source_size_rows_excluded_target_not_observed"], 2)
        self.assertFalse(a["outgoing_all_positive_pairs_size_supported"])

    def test_vacuous_refusal_and_disconnected_control(self):
        empty = t.analyze([o(1, "[]", "[]")], [s(1, 2)])
        self.assertIsNone(empty["eligible_query_source_scope"]["outgoing_all_positive_pairs_size_supported"])
        self.assertEqual(empty["controls"]["cyclic_target_decoy"]["status"], "insufficient_observed_targets")
        p = t.compare_positive(Counter({(1, 2): 3}), Counter({(2, 1): 3}))
        self.assertEqual(p["both_positive_pairs"], 0)
        self.assertFalse(p["outgoing_all_positive_pairs_size_supported"])
        self.assertEqual(p["size_only_rows"], 3)

    def test_direction_controls_and_cyclic_decoy(self):
        r = t.analyze([o(1, "2", "2"), o(2, "3", "3"), o(3, "1", "1")],
                      [s(1, 2), s(2, 3), s(3, 1)])
        c = r["controls"]
        self.assertEqual(c["reversal"]["comparable_nonself_outgoing_pairs"], 3)
        self.assertEqual(c["reversal"]["direct_size_supported_pairs"], 3)
        self.assertEqual(c["reversal"]["reversed_size_supported_pairs"], 0)
        self.assertEqual(c["cyclic_target_decoy"]["original_supported_pairs"], 3)
        self.assertEqual(c["cyclic_target_decoy"]["decoy_supported_pairs"], 0)
        self.assertTrue(c["cyclic_target_decoy"]["same_pair_cardinality"])
        self.assertTrue(c["cyclic_target_decoy"]["same_row_multiplicity_total"])

    def test_reciprocal_positives_not_automatic_negative(self):
        r = t.analyze([o(1, "2", "2"), o(2, "1", "1")], [s(1, 2), s(2, 1)])
        c = r["controls"]["reversal"]
        self.assertEqual(c["both_directions_size_supported_pairs"], 2)
        self.assertEqual(c["reversed_only_supported_pairs"], 0)

    def test_archive_pin_refusal_before_parse(self):
        class FakePath:
            def open(self, *_):
                return io.BytesIO(b"not an archive")
        with self.assertRaisesRegex(t.qc.Refusal, "length pin mismatch"):
            t.run(FakePath())

    def test_archive_member_hash_and_end_to_end(self):
        doc_a, doc_b = b"README", b"notebook (never execute)"
        docs = dict(zip(t.DOC_PINS, (doc_a, doc_b)))
        fp = io.BytesIO()
        with zipfile.ZipFile(fp, "w") as z:
            for n, b in docs.items():
                z.writestr(n, b)
            z.writestr(t.OUT, "query_neuron,outgoing_synapses,outgoing_with_soma\n1,2,2\n")
            z.writestr(t.SIZE, "pre_neuron_id,post_id,bbx,bby,bbz\n1,2,1,2,3\n")
        pins = {n: (len(b), t.sha(b)) for n,b in docs.items()}
        raw = fp.getvalue()
        with patch.object(t.qc, "read_pinned", return_value=raw), patch.object(t, "DOC_PINS", pins):
            r = t.run(Path("unused"))
            self.assertTrue(r["eligible_query_source_scope"]["outgoing_all_positive_pairs_equal_row_multiplicity"])
            self.assertFalse(r["functional_integration_ready"])
            self.assertEqual(r["archive_members"][t.OUT]["sha256"], t.sha(
                b"query_neuron,outgoing_synapses,outgoing_with_soma\n1,2,2\n"))
            # Poison documentation pin; refusal without notebook execution.
            pins[next(iter(pins))] = (len(doc_a), "0" * 64)
            with self.assertRaisesRegex(t.qc.Refusal, "documentation"):
                t.run(Path("unused"))
