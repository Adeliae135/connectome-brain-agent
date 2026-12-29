"""Prospective descriptive biological reference over externally reviewed repeats.

This module does not establish eligibility from raw data or provide a model score.
The caller must obtain trusted digests from a separate completed upstream review
of the exact source inventory and locked heldout repeat membership. A digest
binds that review's contents; it is not a signature or an independent QC check.
"""
from __future__ import annotations

from collections import Counter, defaultdict
from fractions import Fraction
from hashlib import sha256
from itertools import combinations
import json
from math import fsum, isfinite
from statistics import median

from .additional_active import event_f1

SCHEMA = "prospective_exact_repeat_reference_inventory_v1"
STRATA = frozenset({
    "identical_fluctuating", "near_threshold_1s",
    "suprathreshold_1s", "suprathreshold_2s",
})
EXCLUSIONS = frozenset({
    "prior_exposure", "source_integrity", "recording_qc",
    "command_identity", "observable_context", "incomplete_horizon",
    "heldout_membership", "not_reviewed", "other_reviewed_exclusion",
})
EVIDENCE_KEYS = frozenset({
    "recording_qc_sha256", "exact_command_sha256",
    "observable_context_review_sha256", "heldout_membership_sha256",
})
MIN_REPEATS = 4       # #601 exploratory reference minimum, not a fit threshold
MIN_CELLS = 3         # #601 exploratory multi-cell count condition only
MATCH_WINDOW_MS = 5.0 # unchanged legacy event matcher
MAX_CELLS = 256       # computational limits only: fail, never silently truncate
MAX_GROUPS = 1024
MAX_REPEATS = 64
MAX_EVENTS = 10_000
MAX_PAIRS = 100_000
MAX_EVENT_COMPARISONS = 10_000_000


def _require(ok, message):
    if not ok:
        raise ValueError(message)


def _fields(value, names):
    _require(type(value) is dict and set(value) == set(names),
             "missing or unexpected inventory/record field")


def _digest(value):
    return (type(value) is str and len(value) == 64
            and all(c in "0123456789abcdef" for c in value))


def _key(value):
    _require(type(value) is str and 0 < len(value) <= 256,
             "invalid private inventory key")
    return value


def _finite(value):
    try:
        return type(value) in (int, float) and isfinite(value)
    except OverflowError:
        return False


def _bounded_list(value, maximum, minimum=0):
    _require(type(value) is list and minimum <= len(value) <= maximum,
             "invalid or excessive inventory list")


def _review_binding(inventory, expected_review_sha256,
                    expected_source_sha256, expected_holdout_sha256):
    _fields(inventory, {
        "schema", "stratum", "source_inventory_sha256",
        "heldout_lock_sha256", "scoring_horizon_ms", "cells",
    })
    _require(inventory["schema"] == SCHEMA and type(inventory["stratum"]) is str
             and inventory["stratum"] in STRATA,
             "unknown review schema or mixed stratum")
    _require(_finite(inventory["scoring_horizon_ms"])
             and inventory["scoring_horizon_ms"] > 0, "invalid common report horizon")
    if inventory["stratum"].endswith("_1s"):
        _require(inventory["scoring_horizon_ms"] == 1000, "1 s stratum horizon differs")
    if inventory["stratum"].endswith("_2s"):
        _require(inventory["scoring_horizon_ms"] == 2000, "2 s stratum horizon differs")
    for value in (expected_review_sha256, expected_source_sha256,
                  expected_holdout_sha256):
        _require(_digest(value), "missing externally reviewed expected digest")
    _require(inventory["source_inventory_sha256"] == expected_source_sha256
             and inventory["heldout_lock_sha256"] == expected_holdout_sha256,
             "source inventory or heldout lock differs from reviewed pins")
    try:
        encoded = json.dumps(inventory, sort_keys=True, separators=(",", ":"),
                             allow_nan=False, ensure_ascii=True).encode()
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError("noncanonical reviewed inventory") from exc
    _require(sha256(encoded).hexdigest() == expected_review_sha256,
             "review inventory digest differs from external review pin")


def _review_inventory(inventory):
    """Return a complete scope ledger and exact expected record keys."""
    _bounded_list(inventory["cells"], MAX_CELLS, 1)
    coverage = Counter({
        "planned_cells": len(inventory["cells"]), "cells_without_planned_groups": 0,
        "planned_groups": 0, "reviewed_excluded_groups": 0,
        "reviewed_groups_insufficient_repeats": 0, "reference_groups": 0,
        "planned_repeats": 0, "upstream_accepted_repeat_rows": 0,
        "upstream_excluded_repeat_rows": 0, "accepted_rows_in_excluded_groups": 0,
        "accepted_rows_in_insufficient_groups": 0, "reference_repeats": 0,
    })
    group_exclusions, row_exclusions = Counter(), Counter()
    seen_cells, expected, groups = set(), {}, []
    pair_budget = 0

    for cell in inventory["cells"]:
        _fields(cell, {"cell_key", "groups"})
        cell_key = _key(cell["cell_key"])
        _require(cell_key not in seen_cells, "duplicate planned cell")
        seen_cells.add(cell_key)
        _bounded_list(cell["groups"], MAX_GROUPS)
        coverage["cells_without_planned_groups"] += int(not cell["groups"])
        seen_groups, seen_repeats = set(), set()
        for group in cell["groups"]:
            _fields(group, {"group_key", "horizon_ms", "review_status",
                            "exclusion_reason", "review_evidence", "repeats"})
            group_key = _key(group["group_key"])
            _require(group_key not in seen_groups, "duplicate planned group")
            seen_groups.add(group_key)
            coverage["planned_groups"] += 1
            _require(coverage["planned_groups"] <= MAX_GROUPS,
                     "planned group budget exceeded")
            horizon = group["horizon_ms"]
            _require(_finite(horizon) and horizon == inventory["scoring_horizon_ms"],
                     "group differs from predeclared common horizon")
            status, reason = group["review_status"], group["exclusion_reason"]
            admitted = status == "reviewed_eligible_recordings"
            _require(admitted or status == "reviewed_excluded",
                     "unknown upstream review disposition")
            if admitted:
                _require(reason is None, "eligible group has exclusion reason")
                evidence = group["review_evidence"]
                _fields(evidence, EVIDENCE_KEYS)
                _require(all(_digest(value) for value in evidence.values()),
                         "missing externally reviewed group evidence digest")
            else:
                _require(type(reason) is str and reason in EXCLUSIONS
                         and group["review_evidence"] is None,
                         "excluded group needs a registered reason, not eligibility evidence")
                coverage["reviewed_excluded_groups"] += 1
                group_exclusions[reason] += 1

            _bounded_list(group["repeats"], MAX_REPEATS)
            accepted = []
            for repeat in group["repeats"]:
                _fields(repeat, {"repeat_key", "review_status", "exclusion_reason"})
                repeat_key = _key(repeat["repeat_key"])
                _require(repeat_key not in seen_repeats,
                         "duplicate repeat membership in a cell")
                seen_repeats.add(repeat_key)
                coverage["planned_repeats"] += 1
                if repeat["review_status"] == "reviewed_accepted":
                    _require(repeat["exclusion_reason"] is None,
                             "accepted repeat has exclusion reason")
                    accepted.append((cell_key, group_key, repeat_key))
                    coverage["upstream_accepted_repeat_rows"] += 1
                else:
                    _require(repeat["review_status"] == "reviewed_excluded"
                             and type(repeat["exclusion_reason"]) is str
                             and repeat["exclusion_reason"] in EXCLUSIONS,
                             "excluded repeat needs a registered reason")
                    coverage["upstream_excluded_repeat_rows"] += 1
                    row_exclusions[repeat["exclusion_reason"]] += 1

            if not admitted:
                coverage["accepted_rows_in_excluded_groups"] += len(accepted)
                continue
            if len(accepted) < MIN_REPEATS:
                coverage["reviewed_groups_insufficient_repeats"] += 1
                coverage["accepted_rows_in_insufficient_groups"] += len(accepted)
                continue
            coverage["reference_groups"] += 1
            coverage["reference_repeats"] += len(accepted)
            pair_budget += len(accepted) * (len(accepted) - 1) // 2
            _require(pair_budget <= MAX_PAIRS, "pair budget exceeded")
            groups.append((cell_key, tuple(accepted)))
            expected.update({key: float(horizon) for key in accepted})
    _require(coverage["planned_groups"] == coverage["reviewed_excluded_groups"]
             + coverage["reviewed_groups_insufficient_repeats"]
             + coverage["reference_groups"], "group ledger differs")
    _require(coverage["planned_repeats"] == coverage["upstream_excluded_repeat_rows"]
             + coverage["accepted_rows_in_excluded_groups"]
             + coverage["accepted_rows_in_insufficient_groups"]
             + coverage["reference_repeats"], "repeat ledger differs")
    return coverage, group_exclusions, row_exclusions, expected, groups, pair_budget


def _match_records(records, expected, groups):
    """No event records may be supplied for excluded or insufficient groups."""
    result = {}
    for record in records:
        _fields(record, {"cell_key", "group_key", "repeat_key",
                         "observed_ms", "events_ms"})
        key = tuple(_key(record[name]) for name in ("cell_key", "group_key", "repeat_key"))
        _require(key in expected and key not in result,
                 "unexpected, excluded or duplicate event record")
        horizon = expected[key]
        _require(_finite(record["observed_ms"])
                 and record["observed_ms"] >= horizon, "truncated observation")
        events = record["events_ms"]
        _require(type(events) in (list, tuple) and len(events) <= MAX_EVENTS,
                 "invalid or excessive event list")
        _require(all(_finite(t) and 0 <= t <= horizon for t in events)
                 and all(a < b for a, b in zip(events, events[1:])),
                 "nonfinite, unordered, duplicate or out-of-window event")
        result[key] = tuple(float(t) for t in events)
    _require(set(result) == set(expected), "missing expected event records")
    work = sum((len(keys)-1)*sum(len(result[key]) for key in keys)
               for _, keys in groups)
    _require(work <= MAX_EVENT_COMPARISONS, "event comparison budget exceeded")
    return result


def _group_measurements(event_rows):
    pair_kinds = Counter({"both_silent": 0, "both_fired": 0, "mixed": 0})
    count, agreements, every_f1, active_f1, abs_latencies = [], [], [], [], []
    for a, b in combinations(event_rows, 2):
        both = bool(a) and bool(b)
        either = bool(a) or bool(b)
        kind = "both_fired" if both else ("mixed" if either else "both_silent")
        pair_kinds[kind] += 1
        agreements.append(float(bool(a) == bool(b)))
        count.append(abs(len(a)-len(b)))
        f1 = event_f1(a, b, window_ms=MATCH_WINDOW_MS)
        every_f1.append(f1)
        if either:
            active_f1.append(f1)
        if both:
            abs_latencies.append(abs(a[0] - b[0]))
    means = {
        "mean_abs_count_difference": (fsum(count)/len(count), len(count)),
        "event_presence_agreement": (fsum(agreements)/len(agreements), len(agreements)),
        "all_pairs_event_f1_5ms": (fsum(every_f1)/len(every_f1), len(every_f1)),
        "at_least_one_firing_event_f1_5ms":
            (fsum(active_f1)/len(active_f1) if active_f1 else None, len(active_f1)),
        "first_event_absolute_difference_group_median_ms":
            (median(abs_latencies) if abs_latencies else None, len(abs_latencies)),
    }
    return pair_kinds, means


def _summarize_groups(metric_by_cell, *, quantiles=False):
    eligible = [rows for rows in metric_by_cell.values() if rows]
    n_cells = len(eligible)
    summary = {
        "cells": n_cells, "groups": sum(map(len, eligible)),
        "pairs": sum(n for rows in eligible for _, n in rows),
    }
    if quantiles:
        # Equal support groups within each contributing cell, then equal cells.
        weighted = sorted((value, Fraction(1, n_cells*len(rows)))
                          for rows in eligible for value, _ in rows)
        def lower_inverse(q):
            weight = Fraction()
            for value, w in weighted:
                weight += w
                if weight >= q:
                    return value
            return None
        summary["group_median_quantiles_ms"] = {
            name: lower_inverse(q) for name, q in
            (("q25", Fraction(1,4)), ("q50", Fraction(1,2)), ("q75", Fraction(3,4)))
        }
    else:
        summary["mean"] = (fsum(fsum(v for v, _ in rows)/len(rows) for rows in eligible)
                           / n_cells if n_cells else None)
    summary["multi_cell_count_coverage"] = (
        "count_condition_met_only" if n_cells >= MIN_CELLS else "below_minimum")
    return summary


def repeat_reference_summary(inventory, records, *, expected_review_sha256,
                             expected_source_sha256, expected_holdout_sha256):
    """Score only the already reviewed complete prospective heldout membership.

    Arguments are private in-memory structures; no provider, file or model is
    accessed. Expected digest pins MUST be taken from separately authorized
    upstream review, not generated from the supplied inventory at scoring time.
    Returns only non-identifying descriptive aggregates. No prospective
    biological admissibility, irreducible error floor, donor independence,
    calibration/pass criterion, fit improvement or model promotion is inferred.
    """
    _review_binding(inventory, expected_review_sha256,
                    expected_source_sha256, expected_holdout_sha256)
    coverage, groups_excluded, repeats_excluded, expected, groups, pair_budget = (
        _review_inventory(inventory))
    matched = _match_records(records, expected, groups)
    names = ("mean_abs_count_difference", "event_presence_agreement",
             "all_pairs_event_f1_5ms", "at_least_one_firing_event_f1_5ms",
             "first_event_absolute_difference_group_median_ms")
    collected = {name: defaultdict(list) for name in names}
    pair_kinds = Counter({"both_silent": 0, "both_fired": 0, "mixed": 0})
    for cell_key, keys in groups:
        kinds, measurements = _group_measurements([matched[key] for key in keys])
        pair_kinds.update(kinds)
        for name, (value, pairs) in measurements.items():
            if value is not None:
                collected[name][cell_key].append((value, pairs))
    _require(sum(pair_kinds.values()) == pair_budget, "reference pair ledger differs")
    coverage["reference_cells"] = len({cell_key for cell_key, _ in groups})
    coverage["reference_pairs"] = pair_budget
    return {
        "schema": "prospective_exact_repeat_reference_report_v1",
        "stratum": inventory["stratum"], "scoring_horizon_ms": inventory["scoring_horizon_ms"],
        "status": "descriptive_reference_only",
        "eligibility_basis": "externally_reviewed_pins_bound_not_independently_verified",
        "biological_admissibility_inferred": False,
        "donor_independence_inferred": False,
        "pairs_independent": False,
        "fit_or_gate_changed": False,
        "coverage": dict(coverage), "reviewed_group_exclusion_reasons": dict(groups_excluded),
        "reviewed_repeat_exclusion_reasons": dict(repeats_excluded),
        "pair_categories": dict(pair_kinds),
        "metrics": {name: _summarize_groups(collected[name], quantiles=(
            name == "first_event_absolute_difference_group_median_ms")) for name in names},
    }
