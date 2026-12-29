"""Fabricated event lists only; no recording, source access, fit or simulation."""
import copy
from hashlib import sha256
import json
import unittest
from unittest.mock import patch

from data.empirical.human_patchseq import additional_active as legacy
from data.empirical.human_patchseq import repeat_reference as ref


def pin(value):
    return sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
                             allow_nan=False, ensure_ascii=True).encode()).hexdigest()


def group(name, n, *, excluded=None, rejected=0):
    return {
        "group_key": name, "horizon_ms": 1000,
        "review_status": "reviewed_excluded" if excluded else "reviewed_eligible_recordings",
        "exclusion_reason": excluded,
        "review_evidence": None if excluded else {k: "c"*64 for k in ref.EVIDENCE_KEYS},
        "repeats": [
            {"repeat_key": f"{name}-{i}", "review_status": "reviewed_accepted",
             "exclusion_reason": None}
            for i in range(n)
        ] + [
            {"repeat_key": f"{name}-excluded-{i}", "review_status": "reviewed_excluded",
             "exclusion_reason": "recording_qc"}
            for i in range(rejected)
        ],
    }


def inventory(*cells):
    return {
        "schema": ref.SCHEMA, "stratum": "identical_fluctuating", "scoring_horizon_ms": 1000,
        "source_inventory_sha256": "a"*64, "heldout_lock_sha256": "b"*64,
        "cells": [{"cell_key": key, "groups": list(groups)} for key, groups in cells],
    }


def records(cell, group_name, sequences):
    return [
        {"cell_key": cell, "group_key": group_name, "repeat_key": f"{group_name}-{i}",
         "observed_ms": 1000, "events_ms": events}
        for i, events in enumerate(sequences)
    ]


def summarize(plan, rows, **kwargs):
    # These are fabricated external-review pins. Never self-pin at real scoring.
    expected = dict(expected_review_sha256=pin(plan), expected_source_sha256="a"*64,
                    expected_holdout_sha256="b"*64)
    expected.update(kwargs)
    return ref.repeat_reference_summary(plan, rows, **expected)


class RepeatReferenceTests(unittest.TestCase):
    def setUp(self):
        # Even if someone modifies the implementation, synthetic reporting
        # has no reason to run a model, fitting, acquisition or source inspection.
        guards = [patch.object(legacy, name, side_effect=AssertionError("unexpected work"))
                  for name in ("simulate", "fit_train", "training_loss",
                               "acquire_asset", "load_observations")]
        for guard in guards:
            guard.start()
            self.addCleanup(guard.stop)
        self.plan = inventory(("A", [group("g0", 4), group("g1", 4)]),
                              ("B", [group("g2", 6)]))
        self.rows = (records("A", "g0", [[], [], [], []])
                     + records("A", "g1", [[100], [105], [110], [115]])
                     + records("B", "g2", [[100]]*6))

    def test_cell_group_weighting_and_legacy_matcher(self):
        baseline = copy.deepcopy((self.plan, self.rows))
        self.assertIs(ref.event_f1, legacy.event_f1)
        with patch.object(ref, "event_f1", wraps=legacy.event_f1) as matcher:
            out = summarize(self.plan, self.rows)
        self.assertEqual(matcher.call_count, 27)
        self.assertTrue(all(call.kwargs["window_ms"] == 5 for call in matcher.call_args_list))
        self.assertEqual((self.plan, self.rows), baseline)
        self.assertEqual(out["pair_categories"], {"both_silent": 6, "both_fired": 21, "mixed": 0})
        cov = out["coverage"]
        self.assertEqual((cov["reference_cells"], cov["reference_groups"],
                          cov["reference_repeats"], cov["reference_pairs"]), (2, 3, 14, 27))
        m = out["metrics"]
        self.assertAlmostEqual(m["all_pairs_event_f1_5ms"]["mean"], .875)
        self.assertNotAlmostEqual(m["all_pairs_event_f1_5ms"]["mean"], 24/27)
        self.assertAlmostEqual(m["at_least_one_firing_event_f1_5ms"]["mean"], .75)
        self.assertEqual(m["at_least_one_firing_event_f1_5ms"]["pairs"], 21)
        self.assertEqual(m["mean_abs_count_difference"]["mean"], 0)
        self.assertEqual(m["event_presence_agreement"]["mean"], 1)
        t = m["first_event_absolute_difference_group_median_ms"]
        self.assertEqual((t["cells"], t["groups"], t["pairs"]), (2, 2, 21))
        self.assertEqual(t["group_median_quantiles_ms"], {"q25": 0, "q50": 0, "q75": 7.5})
        self.assertEqual(t["multi_cell_count_coverage"], "below_minimum")

    def test_mixed_repeat_quartet(self):
        plan = inventory(("C", [group("m", 4)]))
        out = summarize(plan, records("C", "m", [[], [], [100], [100]]))
        self.assertEqual(out["pair_categories"], {"both_silent": 1, "both_fired": 1, "mixed": 4})
        m = out["metrics"]
        self.assertAlmostEqual(m["event_presence_agreement"]["mean"], 2/6)
        self.assertAlmostEqual(m["mean_abs_count_difference"]["mean"], 4/6)
        self.assertAlmostEqual(m["all_pairs_event_f1_5ms"]["mean"], 2/6)
        self.assertAlmostEqual(m["at_least_one_firing_event_f1_5ms"]["mean"], 1/5)

    def test_empty_active_and_latency_support_remains_none(self):
        out = summarize(inventory(("C", [group("s", 4)])),
                        records("C", "s", [[], [], [], []]))
        self.assertEqual(out["metrics"]["all_pairs_event_f1_5ms"]["mean"], 1)
        a = out["metrics"]["at_least_one_firing_event_f1_5ms"]
        self.assertEqual((a["cells"], a["groups"], a["pairs"], a["mean"]), (0, 0, 0, None))
        t = out["metrics"]["first_event_absolute_difference_group_median_ms"]
        self.assertEqual(t["group_median_quantiles_ms"], {"q25": None, "q50": None, "q75": None})

    def test_single_firing_repeat_no_latency(self):
        out = summarize(inventory(("C", [group("s", 4)])),
                        records("C", "s", [[], [], [], [1000]]))
        m = out["metrics"]
        self.assertEqual(m["at_least_one_firing_event_f1_5ms"]["pairs"], 3)
        self.assertEqual(m["at_least_one_firing_event_f1_5ms"]["mean"], 0)
        self.assertEqual(m["first_event_absolute_difference_group_median_ms"]["pairs"], 0)

    def test_exclusions_and_insufficient_repeats_not_dropped(self):
        plan = inventory(("A", [group("exact", 4, rejected=1),
                                group("nominal", 4, excluded="command_identity"),
                                group("few", 3, rejected=1)]),
                         ("B", [group("prior", 4, excluded="prior_exposure")]),
                         ("empty", []))
        out = summarize(plan, records("A", "exact", [[100]]*4))
        c = out["coverage"]
        self.assertEqual(c["planned_cells"], 3)
        self.assertEqual(c["cells_without_planned_groups"], 1)
        self.assertEqual((c["planned_groups"], c["reviewed_excluded_groups"],
                          c["reviewed_groups_insufficient_repeats"], c["reference_groups"]), (4, 2, 1, 1))
        self.assertEqual((c["planned_repeats"], c["upstream_accepted_repeat_rows"],
                          c["upstream_excluded_repeat_rows"], c["accepted_rows_in_excluded_groups"],
                          c["accepted_rows_in_insufficient_groups"], c["reference_repeats"]),
                         (17, 15, 2, 8, 3, 4))
        self.assertEqual(out["reviewed_group_exclusion_reasons"], {"command_identity": 1, "prior_exposure": 1})
        self.assertEqual(out["reviewed_repeat_exclusion_reasons"], {"recording_qc": 2})
        for extra in (records("A", "nominal", [[100]]),
                      records("B", "prior", [[100]]),
                      records("A", "few", [[100]])):
            with self.assertRaises(ValueError):
                summarize(plan, records("A", "exact", [[100]]*4) + extra)

    def test_no_admitted_groups_is_descriptive_empty_not_pass(self):
        plan = inventory(("A", [group("old", 4, excluded="prior_exposure"), group("few", 3)]))
        out = summarize(plan, [])
        self.assertEqual(out["coverage"]["reference_pairs"], 0)
        self.assertEqual(out["status"], "descriptive_reference_only")
        self.assertIsNone(out["metrics"]["all_pairs_event_f1_5ms"]["mean"])
        self.assertEqual(out["coverage"]["planned_repeats"], 7)
        self.assertFalse(out["biological_admissibility_inferred"])
        self.assertFalse(out["donor_independence_inferred"])
        self.assertFalse(out["fit_or_gate_changed"])

    def test_source_and_holdout_lock_digests_required(self):
        for args in ({"expected_source_sha256": "d"*64}, {"expected_holdout_sha256": "d"*64},
                     {"expected_review_sha256": "d"*64}, {"expected_review_sha256": True}):
            with self.subTest(args=args), self.assertRaises(ValueError):
                summarize(self.plan, self.rows, **args)
        forged = copy.deepcopy(self.plan)
        forged["cells"][0]["groups"][0]["review_evidence"]["observable_context_review_sha256"] = "e"*64
        with self.assertRaises(ValueError):
            summarize(forged, self.rows, expected_review_sha256=pin(self.plan))

    def test_no_boolean_or_nominal_only_evidence(self):
        for evidence in (True, {"exact_command_sha256": "d"*64},
                         dict.fromkeys(ref.EVIDENCE_KEYS, True), None):
            plan = copy.deepcopy(self.plan)
            plan["cells"][0]["groups"][0]["review_evidence"] = evidence
            with self.subTest(evidence=evidence), self.assertRaises(ValueError):
                summarize(plan, self.rows)

    def test_inventory_denies_duplicate_cell_group_or_repeat(self):
        for mutate in (
            lambda p: p["cells"].append(copy.deepcopy(p["cells"][0])),
            lambda p: p["cells"][0]["groups"].append(copy.deepcopy(p["cells"][0]["groups"][0])),
            lambda p: p["cells"][0]["groups"][1]["repeats"][0].update(repeat_key="g0-0"),
        ):
            plan = copy.deepcopy(self.plan)
            mutate(plan)
            with self.assertRaises(ValueError):
                summarize(plan, self.rows)

    def test_unexpected_missing_duplicate_or_wrong_group_record(self):
        wrong = copy.deepcopy(self.rows)
        wrong[0]["group_key"] = "g1"
        for rows in (self.rows[:-1], self.rows + self.rows[:1], wrong):
            with self.assertRaises(ValueError):
                summarize(self.plan, rows)

    def test_event_list_strict_validation_and_complete_horizon(self):
        for bad in ([10, 10], [11, 10], [-1], [1000.01], [float("nan")],
                    [float("inf")], [True], "not events", [10.0]*10001):
            rows = copy.deepcopy(self.rows)
            rows[0]["events_ms"] = bad
            with self.subTest(bad=str(bad)[:20]), self.assertRaises(ValueError):
                summarize(self.plan, rows)
        for bad in (999.99, float("nan"), float("inf"), True):
            rows = copy.deepcopy(self.rows)
            rows[0]["observed_ms"] = bad
            with self.assertRaises(ValueError):
                summarize(self.plan, rows)

    def test_strata_and_common_horizon_cannot_be_pooled(self):
        for modify in (lambda p: p.update(stratum="mixed"),
                       lambda p: p.update(stratum="suprathreshold_2s"),
                       lambda p: p["cells"][0]["groups"][1].update(horizon_ms=999)):
            plan = copy.deepcopy(self.plan)
            modify(plan)
            with self.assertRaises(ValueError):
                summarize(plan, self.rows)

    def test_empty_fixed_duration_scope_still_checks_horizon(self):
        for stratum, bad in (("near_threshold_1s", 2000), ("suprathreshold_2s", 1000)):
            plan = inventory(("A", []))
            plan.update(stratum=stratum, scoring_horizon_ms=bad)
            with self.assertRaises(ValueError):
                summarize(plan, [])
        plan = inventory(("A", []))
        plan.update(stratum="suprathreshold_2s", scoring_horizon_ms=2000)
        self.assertEqual(summarize(plan, [])["coverage"]["reference_groups"], 0)

    def test_matched_boundary_and_endpoint(self):
        plan = inventory(("A", [group("g", 4)]))
        rows = records("A", "g", [[995], [1000], [995], [1000]])
        out = summarize(plan, rows)
        self.assertEqual(out["metrics"]["all_pairs_event_f1_5ms"]["mean"], 1)
        self.assertEqual(out["pair_categories"]["both_fired"], 6)
        rows[1]["events_ms"] = [1000 - .0001]
        rows[0]["events_ms"] = [994]
        out = summarize(plan, rows)
        self.assertLess(out["metrics"]["all_pairs_event_f1_5ms"]["mean"], 1)

    def test_order_invariance_no_keys_or_private_digests_in_output(self):
        p = copy.deepcopy(self.plan)
        p["cells"].reverse()
        for c in p["cells"]:
            c["groups"].reverse()
            for g in c["groups"]:
                g["repeats"].reverse()
        expected = summarize(self.plan, self.rows)
        self.assertEqual(expected, summarize(p, list(reversed(self.rows))))
        result = json.dumps(expected)
        self.assertNotIn("cell_key", result)
        self.assertNotIn("group_key", result)
        self.assertNotIn("repeat_key", result)
        self.assertNotIn("a"*64, result)
        self.assertNotIn("events_ms", result)

    def test_three_cells_count_condition_not_validation(self):
        plan = inventory(*[(name, [group(name, 4)]) for name in ("A", "B", "C")])
        rows = sum([records(name, name, [[100]]*4) for name in ("A", "B", "C")], [])
        out = summarize(plan, rows)
        self.assertEqual(out["metrics"]["all_pairs_event_f1_5ms"]["multi_cell_count_coverage"],
                         "count_condition_met_only")
        self.assertFalse(out["biological_admissibility_inferred"])
        self.assertFalse(out["donor_independence_inferred"])

    def test_resource_budgets_refuse_not_truncate(self):
        with patch.object(ref, "MAX_PAIRS", 5), self.assertRaises(ValueError):
            summarize(self.plan, self.rows)
        with patch.object(ref, "MAX_EVENT_COMPARISONS", 1), self.assertRaises(ValueError):
            summarize(self.plan, self.rows)


if __name__ == "__main__":
    unittest.main()
