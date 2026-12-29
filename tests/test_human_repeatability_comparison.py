"""Fabricated metric fixtures only; no model or records from any real source."""
import copy
import hashlib
import json
import unittest
from unittest.mock import patch

from data.empirical.human_patchseq import repeat_reference as rr
from data.empirical.human_patchseq import repeatability_comparison as cmp

SOURCE = "a" * 64
HOLDOUT = "b" * 64
EVIDENCE = {name: "c" * 64 for name in rr.EVIDENCE_KEYS}
MIXED = [[], [], [100], [300, 400, 500]]
MIXED_FORECAST = ([[100, .25], [300, .25]], .5, [0, 1, 3], [.5, .25, .25])
SILENT = ([], 1.0, [0], [1.0])


def digest(value):
    return hashlib.sha256(json.dumps(
        value, sort_keys=True, separators=(",", ":"), ensure_ascii=True,
        allow_nan=False).encode()).hexdigest()


def build(cells, stratum="near_threshold_1s", horizon=1000):
    """Cells are lists of (events for each repeat, fixed forecast) groups."""
    inventory = {"schema": rr.SCHEMA, "stratum": stratum,
                 "source_inventory_sha256": SOURCE, "heldout_lock_sha256": HOLDOUT,
                 "scoring_horizon_ms": horizon, "cells": []}
    rows, records = [], []
    for i, groups in enumerate(cells):
        cell = {"cell_key": f"private-cell-{i}", "groups": []}
        inventory["cells"].append(cell)
        for j, (events, forecast) in enumerate(groups):
            group = {"group_key": f"private-group-{j}", "horizon_ms": horizon,
                     "review_status": "reviewed_eligible_recordings",
                     "exclusion_reason": None, "review_evidence": dict(EVIDENCE),
                     "repeats": []}
            cell["groups"].append(group)
            for k, spikes in enumerate(events):
                member = {"cell_key": cell["cell_key"], "group_key": group["group_key"],
                          "repeat_key": f"private-repeat-{j}-{k}"}
                group["repeats"].append({
                    "repeat_key": member["repeat_key"],
                    "review_status": "reviewed_accepted", "exclusion_reason": None})
                # A group of fewer than four remains in the review inventory only.
                if len(events) < rr.MIN_REPEATS:
                    continue
                records.append(dict(member, observed_ms=horizon, events_ms=list(spikes)))
                times, silent, supports, weights = copy.deepcopy(forecast)
                rows.append(dict(member, status="predicted", reason=None,
                                 first_events=times, silent_mass=silent,
                                 count_support=supports, count_weights=weights))
    packet = {"schema": cmp.PACKET_SCHEMA, "stratum": stratum, "scoring_horizon_ms": 1000,
              "review_inventory_sha256": digest(inventory),
              "source_inventory_sha256": SOURCE, "heldout_lock_sha256": HOLDOUT,
              "rows": rows}
    return inventory, packet, records


def compare(inventory, packet, records, *, packet_sha=None):
    return cmp.compare_with_repeat_reference(
        inventory, packet, records, expected_review_sha256=digest(inventory),
        expected_source_sha256=SOURCE, expected_holdout_sha256=HOLDOUT,
        expected_forecast_sha256=packet_sha if packet_sha is not None else digest(packet))


def silence(row):
    row.update(first_events=[], silent_mass=1.0, count_support=[0], count_weights=[1.0])


def abstain(row):
    row.update(status="abstained", reason="no_training_support", first_events=None,
               silent_mass=None, count_support=None, count_weights=None)


class TestRepeatabilityComparison(unittest.TestCase):
    def test_exact_proper_score_reference(self):
        x = build([[(MIXED, MIXED_FORECAST)]])
        result = compare(*x)
        expected = {"presence_brier": (1/4, 4/9, 4),
                    "count_crps": (5/8, 10/9, 4),
                    "first_event_ibs": (17/80, 17/45, 4),
                    "conditional_first_event_crps_ms": (50, 200, 2)}
        for name, (a, b, n) in expected.items():
            m = result["metrics"][name]
            self.assertAlmostEqual(m["candidate_loss"], a)
            self.assertAlmostEqual(m["peer_loss"], b)
            self.assertAlmostEqual(m["paired_delta"], a-b)
            self.assertAlmostEqual(m["candidate_over_peer"], a/b)
            self.assertEqual((m["cells"], m["groups"], m["paired_targets"]), (1, 1, n))
        self.assertEqual(result["target_coverage"]["conditional_scored_targets"], 2)
        self.assertFalse(result["targets_independent"])

    def test_equal_cells_then_groups_not_pooled(self):
        result = compare(*build([[(MIXED, MIXED_FORECAST), ([[]]*6, SILENT)],
                                [([[]]*8, SILENT)]]))
        for name, a, b in (("presence_brier", 1/4, 4/9),
                           ("count_crps", 5/8, 10/9),
                           ("first_event_ibs", 17/80, 17/45)):
            m = result["metrics"][name]
            self.assertAlmostEqual(m["candidate_loss"], a/4)
            self.assertAlmostEqual(m["peer_loss"], b/4)
            self.assertEqual(m["paired_targets"], 18)
        self.assertAlmostEqual(
            result["metrics"]["conditional_first_event_crps_ms"]["peer_loss"], 200)

    def test_zero_reference_and_endpoint_boundary(self):
        result = compare(*build([[([[]]*8, SILENT)]]))
        m = result["metrics"]["presence_brier"]
        self.assertEqual((m["candidate_loss"], m["peer_loss"], m["paired_delta"]),
                         (0, 0, 0))
        self.assertIsNone(m["candidate_over_peer"])
        # Event at 1,000 ms differs from silence in endpoint loss, not IBS.
        end = ([[1000, 1.0]], 0.0, [1], [1.0])
        result = compare(*build([[([[]]*4, end)]]))
        m = result["metrics"]["presence_brier"]
        self.assertEqual((m["candidate_loss"], m["peer_loss"], m["paired_delta"]),
                         (1, 0, 1))
        self.assertIsNone(m["candidate_over_peer"])
        self.assertEqual(m["ratio_status"], "zero_peer_loss")
        self.assertEqual(result["metrics"]["first_event_ibs"]["candidate_loss"], 0)
        self.assertEqual(result["metrics"]["count_crps"]["candidate_loss"], 1)
        self.assertIsNone(result["metrics"]["conditional_first_event_crps_ms"]["peer_loss"])

    def test_conditioning_preserves_abstentions_and_zero_probability(self):
        x = build([[(MIXED, MIXED_FORECAST)]])
        abstain(x[1]["rows"][2])
        silence(x[1]["rows"][3])
        result = compare(*x)
        c = result["target_coverage"]
        self.assertEqual((c["predicted_targets"], c["abstained_targets"],
                          c["conditional_eligible_targets"],
                          c["conditional_missing_forecast"],
                          c["conditional_zero_candidate_event_mass"],
                          c["conditional_scored_targets"]), (3, 1, 2, 1, 1, 0))
        self.assertEqual(result["metrics"]["presence_brier"]["paired_targets"], 3)
        self.assertIsNone(result["metrics"]["conditional_first_event_crps_ms"]["candidate_over_peer"])
        self.assertEqual(result["forecast_abstention_reasons"], {"no_training_support": 1})

    def test_single_firing_repeat_not_conditional_support(self):
        result = compare(*build([[([[], [], [], [100]], SILENT)]]))
        self.assertEqual(result["target_coverage"]["firing_without_peer_firing"], 1)
        self.assertEqual(result["target_coverage"]["conditional_eligible_targets"], 0)
        self.assertIsNone(result["metrics"]["conditional_first_event_crps_ms"]["candidate_loss"])

    def test_descriptive_cell_deletion_not_ci(self):
        result = compare(*build([[(MIXED, MIXED_FORECAST)],
                                [([[]]*4, SILENT)], [([[]]*5, SILENT)]]))
        m = result["metrics"]["presence_brier"]
        self.assertAlmostEqual(m["paired_delta"], -7/108)
        self.assertAlmostEqual(m["leave_one_cell_out_delta_range"][0], -7/72)
        self.assertEqual(m["leave_one_cell_out_delta_range"][1], 0)
        self.assertEqual(m["multi_cell_count_coverage"], "count_condition_met_only")
        self.assertEqual(result["uncertainty_semantics"],
                         "cell_deletion_descriptive_sensitivity_not_ci")
        self.assertFalse(result["donor_independence_inferred"])

    def test_lock_checked_before_observations(self):
        x = build([[(MIXED, MIXED_FORECAST)]])
        locked = digest(x[1])
        silence(x[1]["rows"][0])
        class Unreadable:
            def __iter__(self):
                raise AssertionError("outcomes accessed before forecast lock")
        with self.assertRaisesRegex(ValueError, "digest differs"):
            compare(x[0], x[1], Unreadable(), packet_sha=locked)

    def test_exact_coverage_and_membership(self):
        for change in ("drop", "duplicate", "unexpected"):
            x = build([[(MIXED, MIXED_FORECAST)]])
            if change == "drop":
                x[1]["rows"].pop()
            elif change == "duplicate":
                x[1]["rows"][1] = copy.deepcopy(x[1]["rows"][0])
            else:
                x[1]["rows"][0]["repeat_key"] = "unexpected"
            with self.subTest(change=change), self.assertRaises(ValueError):
                compare(*x)

    def test_forecast_coherence_and_type_guards(self):
        for bad in ("coherence", "bool_count", "bool_event_weight", "mass"):
            x = build([[(MIXED, MIXED_FORECAST)]])
            row = x[1]["rows"][0]
            if bad == "coherence":
                row["count_weights"] = [.25, .5, .25]
            elif bad == "bool_count":
                row["count_support"][0] = False
            elif bad == "bool_event_weight":
                row["first_events"][0][1] = True
            else:
                row["silent_mass"] = .6
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                compare(*x)

    def test_packet_bounds_and_external_source_binding(self):
        x = build([[(MIXED, MIXED_FORECAST)]])
        # Two individually valid rows exceed the aggregate support budget.
        with patch.object(cmp, "MAX_POINTS", 8):
            with self.assertRaisesRegex(ValueError, "support budget"):
                compare(*x)
        x = build([[(MIXED, MIXED_FORECAST)]])
        x[1]["source_inventory_sha256"] = "d"*64
        with self.assertRaisesRegex(ValueError, "external review/source/holdout pins"):
            compare(*x)

    def test_incomplete_record_never_silence(self):
        x = build([[(MIXED, MIXED_FORECAST)]])
        x[2][0]["observed_ms"] = 999
        with self.assertRaisesRegex(ValueError, "truncated observation"):
            compare(*x)
        x = build([[(MIXED, MIXED_FORECAST)]])
        x[2][2]["events_ms"] = [100, 100]
        with self.assertRaises(ValueError):
            compare(*x)

    def test_unsupported_horizons_and_strata(self):
        for stratum, horizon in (("suprathreshold_2s", 2000), ("identical_fluctuating", 1000)):
            with self.subTest(stratum=stratum), self.assertRaisesRegex(ValueError, "1 s square"):
                compare(*build([[(MIXED, MIXED_FORECAST)]], stratum=stratum, horizon=horizon))

    def test_exclusions_and_empty_cohort_denominators(self):
        x = build([[([[]]*3, SILENT)], []])
        # Review-level exclusions and zero-group cells stay in the denominator.
        g = x[0]["cells"][0]["groups"][0]
        g.update(review_status="reviewed_excluded", exclusion_reason="prior_exposure",
                 review_evidence=None)
        x[1]["review_inventory_sha256"] = digest(x[0])
        result = compare(*x)
        self.assertEqual(result["coverage"]["planned_cells"], 2)
        self.assertEqual(result["coverage"]["accepted_rows_in_excluded_groups"], 3)
        self.assertEqual(result["reviewed_group_exclusion_reasons"], {"prior_exposure": 1})
        self.assertEqual(result["coverage"]["reference_repeats"], 0)
        self.assertIsNone(result["metrics"]["presence_brier"]["candidate_over_peer"])
        x = build([[([[]]*3, SILENT)]])
        self.assertEqual(compare(*x)["coverage"]["reviewed_groups_insufficient_repeats"], 1)

    def test_order_invariance_inputs_unmodified_and_sanitized(self):
        x = build([[(MIXED, MIXED_FORECAST), ([[]]*4, SILENT)], [([[]]*5, SILENT)]])
        snapshot = copy.deepcopy(x)
        a = compare(*x)
        self.assertEqual(x, snapshot)
        x[0]["cells"].reverse()
        for cell in x[0]["cells"]:
            cell["groups"].reverse()
            for g in cell["groups"]:
                g["repeats"].reverse()
        x[1]["review_inventory_sha256"] = digest(x[0])
        x[1]["rows"].reverse()
        x[2].reverse()
        b = compare(*x)
        self.assertEqual(a, b)
        text = json.dumps(b)
        for private in ("private-cell-", "private-group-", "private-repeat-",
                        SOURCE, HOLDOUT, digest(x[1]), "events_ms"):
            self.assertNotIn(private, text)
        self.assertFalse(b["fit_or_gate_changed"])


if __name__ == "__main__":
    unittest.main()
