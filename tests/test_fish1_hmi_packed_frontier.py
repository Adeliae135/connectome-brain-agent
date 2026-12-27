"""Synthetic CPU tests for packed observed structural message transport."""
from __future__ import annotations

import hashlib
import io
import itertools
import json
import unittest
from unittest.mock import patch

import numpy as np
from scipy.sparse import csr_matrix

from scripts import fish1_hmi_packed_frontier as packed
from data.microconnectome import h01_sparse_transport as sparse
from data.microconnectome import h01_hybrid_transport as hybrid


def graph(n=9):
    # Non-byte-aligned vertex extent, repeated anatomical contacts collapsed
    # into exact counts, converging targets, self-pair, and zero outdegree.
    pre = [0, 0, 0, 0, 1, 1, 3, 3, 7, 8]
    post = [1, 1, 4, 8, 4, 4, 3, 8, 1, 0]
    return csr_matrix((np.ones(len(pre), dtype=np.int64), (pre, post)), shape=(n, n))


def bytes_path(blob):
    class Input:
        def open(self, mode):
            assert mode == "rb"
            return io.BytesIO(blob)
    return Input()


class FishHmiPackedFrontierTest(unittest.TestCase):
    def test_all_frontiers_exact_and_duplicates(self):
        m = graph()
        p = packed.prepare(m)
        h = hybrid.prepare(m)
        d = m.toarray() != 0
        t = m.T.tocsr()
        before = packed.matrix_digest(m)
        plan_before = packed.plan_digest(p)
        for k in range(m.shape[0]+1):
            for subset in itertools.combinations(range(m.shape[0]), k):
                active = np.asarray(subset, dtype=np.int64)
                expected = np.flatnonzero(np.any(d[active], axis=0)).astype(np.int64)
                for value in (packed.project(p, active), sparse.sparse_transport(m, active),
                              sparse.dense_frontier_transport(t, active), hybrid.project(h, active),
                              packed.dense_bool_project(d, active)):
                    self.assertEqual(value.dtype, np.int64)
                    self.assertTrue(np.array_equal(value, expected))
        self.assertEqual(packed.matrix_digest(m), before)
        self.assertEqual(packed.plan_digest(p), plan_before)
        self.assertEqual(m[0, 1], 2)
        self.assertEqual(m[1, 4], 2)
        self.assertEqual(packed.project(p, np.array([0, 1], np.int64)).tolist(), [1, 4, 8])

    def test_invalid_active_bounds_identity(self):
        p = packed.prepare(graph())
        for active in (np.array([-1, 0]), np.array([9]), np.array([2, 1]),
                       np.array([1, 1]), np.array([1.0]), np.array([[1]]),
                       np.array([True]), [1]):
            with self.subTest(active=str(active)), self.assertRaises(ValueError):
                packed.project(p, active)

    def test_plan_owns_graph_and_outputs(self):
        m = graph()
        p = packed.prepare(m)
        original = packed.plan_digest(p)
        # Caller mutation after prepare does not affect the candidate plan.
        m.indices[:] = 0
        for active in (np.array([0]), np.array([0, 1]), np.arange(9)):
            a = packed.project(p, active)
            self.assertGreater(len(a), 0)
            a[:] = 99
        self.assertEqual(packed.plan_digest(p), original)
        self.assertEqual(packed.project(p, np.array([0])).tolist(), [1, 4, 8])
        self.assertFalse(p.indptr.flags.writeable)
        self.assertFalse(p.indices.flags.writeable)
        self.assertFalse(p.all_destinations.flags.writeable)

    def test_zero_edges_and_boundary_bits(self):
        for n in (1, 7, 8, 9, 16, 17):
            empty = csr_matrix((n, n), dtype=np.int64)
            p = packed.prepare(empty)
            for active in (np.empty(0, np.int64), np.array([0], np.int64), np.arange(n)):
                self.assertEqual(packed.project(p, active).size, 0)
        m = csr_matrix((np.ones(2, np.int64), ([0, 1], [8, 16])), shape=(17, 17))
        p = packed.prepare(m)
        self.assertEqual(packed.project(p, np.array([0, 1])).tolist(), [8, 16])

    def test_graph_and_projection_caps(self):
        m = graph()
        with patch.object(packed, "MAX_VERTICES", 8):
            with self.assertRaises(ValueError):
                packed.prepare(m)
        with patch.object(packed, "MAX_PAIRS", 1):
            with self.assertRaises(ValueError):
                packed.prepare(m)
        with self.assertRaises(ValueError):
            packed.prepare(m.astype(np.float32))
        with self.assertRaises(ValueError):
            packed.prepare(-m)
        for count in (0, packed.PROJECTIONS+1):
            with self.assertRaises(ValueError):
                list(packed.schedules(m, count))
        with self.assertRaises(ValueError):
            packed.benchmark(m, projections=2, repeats=4)

    def test_uniform_schedules_and_nonempty_diagnostic(self):
        # Same vertex count as actual report but synthetic topology only.
        m = csr_matrix((np.ones(3, np.int64), ([0, 2, 840], [840, 2, 0])), shape=(841, 841))
        rows = list(packed.schedules(m, 16))
        self.assertEqual([x[0]["active_vertices"] for x in rows], [1, 8, 84, 841, 1])
        self.assertEqual([x[0]["requested_fraction"] for x in rows[:4]],
                         [[1, 1000], [1, 100], [1, 10], [1, 1]])
        self.assertEqual(rows[-1][0]["regime"], "observed_nonzero_outdegree_singleton")
        self.assertEqual(rows[-1][0]["eligible_observed_sources"], 3)
        self.assertEqual([x[0] for x in rows[-1][1]][:4], [0, 2, 840, 0])
        self.assertTrue(all(not a.flags.writeable for _, schedule in rows for a in schedule))
        self.assertEqual([packed.schedule_digest(x[1]) for x in rows],
                         [packed.schedule_digest(x[1]) for x in packed.schedules(m, 16)])

    def test_accounting_pair_vs_multiplicity_and_convergence(self):
        m = graph()
        schedule = [np.array([0, 1], np.int64), np.array([2, 5], np.int64)]
        d = m.toarray() != 0
        truth = [packed.dense_bool_project(d, a) for a in schedule]
        x = packed.workload_accounting(m, schedule, truth)
        self.assertEqual(x["active_observed_directed_pair_visits"], 4)
        self.assertEqual(x["active_raw_contact_multiplicity"], 6)
        self.assertEqual(x["active_duplicate_contact_multiplicity_above_pairs"], 2)
        self.assertEqual(x["unique_destination_visits"], 3)
        self.assertEqual(x["convergent_pair_visits_above_unique_destinations"], 1)
        self.assertEqual(x["active_zero_observed_outdegree_selections"], 2)
        self.assertEqual(x["empty_destination_projections"], 1)
        self.assertEqual(x["packed_mask_or_row_operations"], 4)
        self.assertEqual(x["packed_nonempty_multi_unpack_bit_opportunities"], 9)

    def test_paired_harness_checks_every_array_and_no_adoption(self):
        m = graph()
        report = packed.benchmark(m, projections=8)
        # Timing values are not expected to win on any synthetic fixture.
        self.assertFalse(report["default_adoption"])
        self.assertTrue(report["source_matrix_and_packed_plan_unmodified"])
        self.assertEqual(len(report["results"]), 5)
        for r in report["results"]:
            self.assertTrue(r["all_warm_and_timed_destination_arrays_exact"])
            self.assertTrue(r["all_edge_removed_control_exact_empty"])
            self.assertEqual(set(r["times_seconds"]), set(packed.METHODS))
            self.assertEqual({len(v) for v in r["times_seconds"].values()}, {5})
            self.assertEqual({len(v) for v in r["timing_order_by_repetition"]}, {5})
            for j, order in enumerate(r["timing_order_by_repetition"]):
                self.assertEqual(order, list(packed.METHODS[j:] + packed.METHODS[:j]))
        json.dumps(report, allow_nan=False)

    def test_parity_rejects_same_count_wrong_destination(self):
        with self.assertRaises(ValueError):
            packed.require_equal(np.array([1, 3], np.int64),
                                 np.array([1, 4], np.int64), method="synthetic")
        # A timed-only corruption after warmup must still be caught.
        original = packed.project
        calls = 0
        def corrupt(plan, active):
            nonlocal calls
            calls += 1
            value = original(plan, active)
            # With 2 projections, first two candidate calls are warmup;
            # untimed zero-control calls have no destinations to corrupt.
            if calls > 2 and value.size:
                value[0] = (value[0]+1) % plan.n
            return value
        with patch.object(packed, "project", side_effect=corrupt):
            with self.assertRaises(ValueError):
                packed.benchmark(graph(), projections=2)

    def test_pinned_report_fails_closed(self):
        report = {"kind": "fish1_hmi_output_only_induced_topology_v1",
                  "prior_output_only_qc_counters_exact": True, "outputs_only": True,
                  "inputs_not_summed_or_joined": True, "ten_hmi_cross_join": False,
                  "functional_integration_ready": False}
        raw = json.dumps(report).encode()
        with patch.object(packed, "REPORT_SHA256", hashlib.sha256(raw).hexdigest()), \
             patch.object(packed, "REPORT_BLOB", packed.hmi.git_blob(raw)):
            self.assertEqual(packed.load_topology_report(bytes_path(raw)), report)
            with self.assertRaises(ValueError):
                packed.load_topology_report(bytes_path(raw + b" "))
        report["outputs_only"] = False
        raw = json.dumps(report).encode()
        with patch.object(packed, "REPORT_SHA256", hashlib.sha256(raw).hexdigest()), \
             patch.object(packed, "REPORT_BLOB", packed.hmi.git_blob(raw)):
            with self.assertRaises(ValueError):
                packed.load_topology_report(bytes_path(raw))


if __name__ == "__main__":
    unittest.main()
