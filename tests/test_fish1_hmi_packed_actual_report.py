"""Regression guard for the exact measured Fish1 HMI CPU projection report.

Checks the aggregate receipt and independently recomputes every timing gate.
No raw source acquisition, rerun, runtime adoption or neuronal-speed claim.
"""
from __future__ import annotations

from copy import deepcopy
import hashlib
import json
import math
from pathlib import Path
import statistics
import unittest

REPORT_PATH = (Path(__file__).resolve().parents[1] /
               "data/empirical/fish1_static/hmi_packed_frontier_actual.json")
REPORT_SIZE = 28539
REPORT_SHA256 = "364718257ef894b8d1dfd488538340623c4c32dab892736b4715ef0252dada0b"
REPORT_BLOB = "bea1e22580c152dd3c60e961be8e60e33d95e250"
METHODS = ("dense_bool", "full_csr", "active_csr", "hybrid", "packed")
FRACTIONS = ([1, 1000], [1, 100], [1, 10], [1, 1], None)
BEST_BASELINES = ("active_csr", "dense_bool", "full_csr", "hybrid", "dense_bool")
EXPECTED_GATE = (True, True, False, False, True)
EMPTY_PROJECTIONS = (245, 171, 5, 0, 0)
EXPECTED_WINS = (5, 5, 0, 2, 5)
N, PAIRS, CONTACTS, PROJECTIONS, REPEATS = 841, 1212, 1509, 256, 5
SOURCE_PIN = {"generation": "1778524806228774", "size": 1467376,
              "md5": "d7949e9619c0dec09b334f7962945daa",
              "sha256": "5507d2d32e0a111faf8a07ab69edb33f8325f4a1bbc3c74ddd5fb33f6383feca"}
SOURCE_MODULES = [
    {"module": "scripts.fish1_hmi_output_topology",
     "git_blob": "d1ccba0a1d57538b15f29878e492d0a705b39a0b",
     "sha256": "2a122aaa03bc46cd07f1c30f69d8feb512d899f0e54144623722a5125541854a"},
    {"module": "data.microconnectome.h01_sparse_transport",
     "git_blob": "2e4565c34ba33fa0b28d8193402b7eb6b04746dc",
     "sha256": "403cb79d8a2162bb20a2e1ce8bde988ba44e91d13ce6a08790af3ed1339bd025"},
    {"module": "data.microconnectome.h01_hybrid_transport",
     "git_blob": "de8005147410604870a106f00d726ab649ef42d6",
     "sha256": "f56d905e0ff7e0ee7fef4463ffc3b82a8d544fac54b0e11246456008def6afda"},
]


def require(condition, label):
    if not condition:
        raise AssertionError(label)


def close(a, b):
    return math.isclose(a, b, rel_tol=1e-12, abs_tol=1e-15)


def read_pinned(raw):
    require(len(raw) == REPORT_SIZE, "actual receipt length changed")
    require(hashlib.sha256(raw).hexdigest() == REPORT_SHA256, "actual receipt SHA256 changed")
    blob = hashlib.sha1(b"blob " + str(len(raw)).encode() + b"\0" + raw).hexdigest()
    require(blob == REPORT_BLOB, "actual receipt Git blob changed")
    return json.loads(raw)


def verify_receipt(d):
    require(d["kind"] == "fish1_hmi_packed_frontier_transport_screen_v1", "wrong report kind")
    require(d["base_commit"] == "8959f93bb45f9d9b4190b6032e027420a305680d", "wrong source base")
    require(d["source_hmi_pin"] == SOURCE_PIN, "source archive changed")
    require(d["source_module_pins"] == SOURCE_MODULES, "source module pins changed")
    require(d["topology_report_blob"] == "434e6e2ee8697400e372c0391042c3f44d4eba96", "topology report blob")
    require(d["topology_report_sha256"] == "7fabf74edc8e7b99d7a373fbb90fed303e386748d81171862ac2836758df6409", "topology report SHA256")
    require(d["private_full_observed_graph_sha256"] == "b942119281b09cd1cf302122344feb7d0d3d9100c1be918dd6faf7b4812df9ae", "exact private graph identity")
    require(d["not_neuronal_step_speed"] is True and d["source_matrix_and_packed_plan_unmodified"] is True, "scope/state flags")
    require(d["default_adoption"] is False and d["functional_integration_ready"] is False
            and d["physiological_weights_sign_delay_inferred"] is False
            and d["biological_validation"] == "not_established", "nonpromotion flags")
    g = d["full_observed_graph"]
    require((g["observed_id_vertices"], g["observed_directed_pairs"],
             g["observed_identified_contact_multiplicity"]) == (N, PAIRS, CONTACTS), "same observed graph")
    require(g["ordered_pairs_without_observed_positive_contact"] == N*N-PAIRS, "unobserved pair count")
    require(d["graph_coverage"]["vertex_output_row_states"] ==
            {"complete": 42, "malformed": 0, "missing": 799, "unlisted": 0}, "coverage scope")
    require(d["activity_seed"] == 20261227 and d["activity_fractions"] == list(FRACTIONS[:4]),
            "frozen activity protocol")
    require(d["projections_per_regime"] == PROJECTIONS and d["paired_repetitions"] == REPEATS,
            "fixed timing shape")
    require(len(d["results"]) == 5, "missing regime")
    expected_order = [list(METHODS[i:]+METHODS[:i]) for i in range(REPEATS)]
    seen_digests = set()
    for i, row in enumerate(d["results"]):
        fraction = FRACTIONS[i]
        k = max(1, (N*fraction[0]+fraction[1]//2)//fraction[1]) if fraction else 1
        require(row["requested_fraction"] == fraction and row["active_vertices"] == k
                and close(row["actual_fraction"], k/N), "requested vs actual activity")
        regime = "uniform_observed_ids" if fraction else "observed_nonzero_outdegree_singleton"
        require(row["regime"] == regime, "uniform vs singleton diagnostic mixed")
        if not fraction:
            require(row["eligible_observed_sources"] == 40, "eligible observed singleton sources")
        digest = row["schedule_sha256"]
        require(len(digest) == 64 and all(c in "0123456789abcdef" for c in digest)
                and digest not in seen_digests, "schedule digest")
        seen_digests.add(digest)
        require(row["all_warm_and_timed_destination_arrays_exact"] is True
                and row["all_edge_removed_control_exact_empty"] is True, "exact transport controls")
        require(row["timing_order_by_repetition"] == expected_order, "paired order rotation")
        times = row["times_seconds"]
        require(set(times) == set(METHODS), "all five timed arms")
        medians = {}
        for method in METHODS:
            t = times[method]
            require(len(t) == REPEATS and all(math.isfinite(x) and x > 0 for x in t), "positive finite paired timings")
            medians[method] = statistics.median(t)
            require(close(row["median_seconds"][method], medians[method]), "median arithmetic")
            require(close(row["projections_per_second"][method], PROJECTIONS/medians[method]), "rate arithmetic")
        fastest = min(METHODS[:-1], key=lambda name: (medians[name], name))
        require(fastest == BEST_BASELINES[i] == row["fastest_baseline_by_median"], "fastest baseline selection")
        require(set(row["packed_vs_baselines"]) == set(METHODS[:-1]), "all baseline comparisons retained")
        for method in METHODS[:-1]:
            ratios = [x/y for x, y in zip(times[method], times["packed"], strict=True)]
            comparison = row["packed_vs_baselines"][method]
            require(len(comparison["paired_speedup"]) == REPEATS and
                    all(close(a,b) for a,b in zip(ratios, comparison["paired_speedup"], strict=True)),
                    "paired speedup arithmetic")
            require(close(comparison["paired_median_speedup"], statistics.median(ratios)),
                    "paired median speedup arithmetic")
            require(comparison["packed_wins"] == sum(x > 1 for x in ratios), "paired win arithmetic")
        comparison = row["packed_vs_baselines"][fastest]
        gate = comparison["paired_median_speedup"] >= 1.05 and comparison["packed_wins"] == REPEATS
        require(gate is EXPECTED_GATE[i] and row["packed_screen_5percent_and_5of5"] is gate,
                "regime-specific review screen including failures")
        require(comparison["packed_wins"] == EXPECTED_WINS[i], "observed paired wins")
        w = row["workload"]
        require(w["projections"] == PROJECTIONS and w["active_vertex_selections"] == k*PROJECTIONS,
                "fixed projection workload")
        require(w["active_nonzero_observed_outdegree_selections"]+w["active_zero_observed_outdegree_selections"]
                == w["active_vertex_selections"], "observed outgoing availability partition")
        require(w["empty_destination_projections"] == EMPTY_PROJECTIONS[i]
                and w["nonempty_destination_projections"]+w["empty_destination_projections"] == PROJECTIONS,
                "empty projections disclosed")
        pair_visits, contact_visits, unique = (w["active_observed_directed_pair_visits"],
                                              w["active_raw_contact_multiplicity"],
                                              w["unique_destination_visits"])
        require(contact_visits >= pair_visits >= unique >= 0, "contact/pair/target accounting")
        require(w["active_duplicate_contact_multiplicity_above_pairs"] == contact_visits-pair_visits
                and w["convergent_pair_visits_above_unique_destinations"] == pair_visits-unique,
                "duplicate/convergent accounting")
        require(w["full_csr_pair_visit_opportunities"] == PAIRS*PROJECTIONS
                and w["true_dense_selected_cell_opportunities"] == N*k*PROJECTIONS,
                "baseline logical work accounting")
        hybrid_mode = "cached_all" if k == N else "active_csr" if 100*k <= N else "full_pair_mask"
        expected_hybrid = 0 if hybrid_mode == "cached_all" else pair_visits if hybrid_mode == "active_csr" else PAIRS*PROJECTIONS
        require(w["hybrid_branch"] == hybrid_mode and w["hybrid_logical_pair_visit_opportunities"] == expected_hybrid, "hybrid branch/work")
        or_ops = k*PROJECTIONS if 1 < k < N else 0
        require(w["packed_mask_or_row_operations"] == or_ops
                and w["packed_fixed_width_union_byte_upper_bound"] == or_ops*((N+7)//8)
                and w["packed_nonempty_multi_unpack_bit_opportunities"]
                == (N*w["nonempty_destination_projections"] if or_ops else 0), "packed logical work")
        require(w["not_hardware_memory_traffic_or_neural_operations"] is True, "logical work scope")
        if k == N:
            require(pair_visits == PAIRS*PROJECTIONS and contact_visits == CONTACTS*PROJECTIONS
                    and w["active_nonzero_observed_outdegree_selections"] == 40*PROJECTIONS,
                    "all-source count conservation")
        if not fraction:
            require(w["active_zero_observed_outdegree_selections"] == 0
                    and w["nonempty_destination_projections"] == PROJECTIONS
                    and w["convergent_pair_visits_above_unique_destinations"] == 0,
                    "nonempty singleton diagnostic")
    memory = d["memory_accounting"]
    require(memory["dense_bool_payload_bytes"] == N*N
            and memory["packed"]["fixed_width_mask_capacity_bytes"] == N*((N+7)//8)
            and memory["packed"]["owned_numpy_payload_bytes"] == 14856
            and memory["packed"]["python_mask_tuple_and_unique_int_object_bytes"] == 11800
            and memory["packed"]["not_rss_or_peak_memory"] is True, "persistent memory accounting scope")
    require(set(d["preparation_seconds"]) ==
            {"active_csr_seconds", "dense_bool_seconds", "full_csr_transpose_seconds",
             "hybrid_seconds", "packed_seconds"}
            and all(math.isfinite(x) and x >= 0 for x in d["preparation_seconds"].values()),
            "setup time reported separately")


class FishHmiPackedActualReportTest(unittest.TestCase):
    def test_exact_aggregate_receipt_and_all_arithmetic(self):
        d = read_pinned(REPORT_PATH.read_bytes())
        verify_receipt(d)

    def test_modified_receipt_refused(self):
        raw = REPORT_PATH.read_bytes()
        with self.assertRaises(AssertionError):
            read_pinned(raw+b" ")
        with self.assertRaises(AssertionError):
            read_pinned(raw[:-1]+b" ")

    def test_arithmetic_and_failed_regime_cannot_be_relabelled(self):
        d = read_pinned(REPORT_PATH.read_bytes())
        changed = deepcopy(d)
        changed["results"][2]["packed_screen_5percent_and_5of5"] = True
        with self.assertRaises(AssertionError):
            verify_receipt(changed)
        changed = deepcopy(d)
        changed["results"][0]["projections_per_second"]["packed"] *= 2
        with self.assertRaises(AssertionError):
            verify_receipt(changed)
        changed = deepcopy(d)
        changed["results"][-1]["workload"]["empty_destination_projections"] = 1
        with self.assertRaises(AssertionError):
            verify_receipt(changed)


if __name__ == "__main__":
    unittest.main()
