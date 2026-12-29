"""Prospective 1 s heldout comparisons against descriptive peer repeat forecasts.

Only previously reviewed memberships and externally pinned predictions qualify.
The peer reference is heldout descriptive evidence, not a deployable control.
No acquisition, fitting, model call, legacy criterion, or biological pass.
"""
from collections import Counter, defaultdict
from hashlib import sha256
import json
from math import fsum, isfinite

from . import count_distribution as count
from . import first_event_forecast as event
from . import repeat_reference as review

PACKET_SCHEMA = "prospective_repeat_comparison_forecast_v1"
STRATA = frozenset({"near_threshold_1s", "suprathreshold_1s"})
ABSTENTIONS = frozenset({"outside_frozen_scope", "no_training_support",
                         "forecast_unavailable"})
MAX_POINTS = 200_000  # Computational guard, never silently discard a record.
MASS_TOL = 1e-10     # Arithmetic consistency only, not a biological margin.
METRICS = ("presence_brier", "count_crps", "first_event_ibs",
           "conditional_first_event_crps_ms")
ROW_FIELDS = {"cell_key", "group_key", "repeat_key", "status", "reason",
              "first_events", "silent_mass", "count_support", "count_weights"}


def _require(ok, message):
    if not ok:
        raise ValueError(message)


def _canonical_sha(value):
    try:
        encoded = json.dumps(value, sort_keys=True, separators=(",", ":"),
                             ensure_ascii=True, allow_nan=False).encode()
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError("noncanonical forecast packet") from exc
    return sha256(encoded).hexdigest()


def _forecast_packet(packet, expected, inventory, review_sha, source_sha,
                     holdout_sha, expected_forecast_sha):
    review._fields(packet, {"schema", "stratum", "scoring_horizon_ms",
                           "review_inventory_sha256", "source_inventory_sha256",
                           "heldout_lock_sha256", "rows"})
    _require(packet["schema"] == PACKET_SCHEMA
             and packet["stratum"] == inventory["stratum"]
             and type(packet["scoring_horizon_ms"]) in (int, float)
             and packet["scoring_horizon_ms"] == event.HORIZON_MS,
             "forecast scope differs from the reviewed 1 s stratum")
    _require(packet["review_inventory_sha256"] == review_sha
             and packet["source_inventory_sha256"] == source_sha
             and packet["heldout_lock_sha256"] == holdout_sha
             and review._digest(expected_forecast_sha),
             "forecast packet must bind external review/source/holdout pins")
    review._bounded_list(packet["rows"], len(expected), len(expected))

    result, reasons = {}, Counter()
    points = 0
    for row in packet["rows"]:
        review._fields(row, ROW_FIELDS)
        key = tuple(review._key(row[name]) for name in
                    ("cell_key", "group_key", "repeat_key"))
        _require(key in expected and key not in result,
                 "unexpected or duplicate forecast membership")
        if row["status"] == "abstained":
            _require(type(row["reason"]) is str and row["reason"] in ABSTENTIONS
                     and all(row[k] is None for k in
                             ("first_events", "silent_mass", "count_support",
                              "count_weights")),
                     "invalid predeclared abstention")
            reasons[row["reason"]] += 1
            result[key] = None
            continue
        _require(row["status"] == "predicted" and row["reason"] is None,
                 "unknown forecast row disposition")
        first, silent, support, weights = (row[k] for k in
            ("first_events", "silent_mass", "count_support", "count_weights"))
        review._bounded_list(first, MAX_POINTS)
        review._bounded_list(support, MAX_POINTS, 1)
        review._bounded_list(weights, len(support), len(support))
        points += len(first) + len(support)
        _require(points <= MAX_POINTS, "forecast support budget exceeded")
        _require(all(type(pair) is list and len(pair) == 2
                     and all(review._finite(v) for v in pair) for pair in first)
                 and review._finite(silent)
                 and all(type(k) is int and 0 <= k <= review.MAX_EVENTS
                         for k in support)
                 and all(review._finite(w) for w in weights),
                 "malformed forecast support or mass")
        first = event.Distribution(tuple(tuple(pair) for pair in first), silent)
        counts = count.DiscreteForecast(tuple(support), tuple(weights))
        p0 = counts.weights[0] if counts.support[0] == 0 else 0.0
        _require(abs(fsum(counts.weights)-1.0) <= MASS_TOL
                 and abs(p0-first.silent_mass) <= MASS_TOL
                 and abs(counts.probability_spike-(1.0-first.silent_mass))
                     <= MASS_TOL,
                 "incoherent forecast presence marginals")
        result[key] = (first, counts)
    _require(set(result) == set(expected), "missing locked forecast membership")
    _require(_canonical_sha(packet) == expected_forecast_sha,
             "forecast packet digest differs from external lock")
    return result, reasons


def _peer_forecasts(other):
    """Use only other accepted members of the exact group, never the target."""
    times = Counter(x[0] if x else None for x in other)
    n = len(other)
    first = event.Distribution(
        tuple(sorted((t, k/n) for t, k in times.items() if t is not None)),
        times.get(None, 0)/n)
    counts = count.distribution([(len(x), 1.0) for x in other])
    return first, counts


def _conditional(first):
    p = fsum(w for _, w in first.events)
    if not p:
        return None
    return event.Distribution(tuple((t, w/p) for t, w in first.events), 0.0)


def _score(first, counts, observed):
    y = observed[0] if observed else None
    scores = first.score(y, observed_ms=event.HORIZON_MS)
    return {"presence_brier": scores["any_event_brier"],
            "count_crps": counts.crps(len(observed)),
            "first_event_ibs": scores["first_event_ibs"]}


def _mean(values):
    return fsum(values)/len(values)


def _summary(by_cell):
    """Average paired targets within group, groups within cell, cells equally."""
    cells = []
    for rows in by_cell.values():
        if rows:
            cells.append((_mean([a for a, _, _, _ in rows]),
                          _mean([b for _, b, _, _ in rows]),
                          _mean([d for _, _, d, _ in rows]),
                          len(rows), sum(n for _, _, _, n in rows)))
    result = {"cells": len(cells), "groups": sum(x[3] for x in cells),
              "paired_targets": sum(x[4] for x in cells),
              "candidate_loss": None, "peer_loss": None, "paired_delta": None,
              "candidate_over_peer": None, "ratio_status": "no_paired_support",
              "leave_one_cell_out_delta_range": None,
              "multi_cell_count_coverage": "count_condition_met_only"
                  if len(cells) >= review.MIN_CELLS else "below_minimum"}
    if not cells:
        return result
    a, b, d = (_mean([x[i] for x in cells]) for i in range(3))
    result.update(candidate_loss=a, peer_loss=b, paired_delta=d)
    if b == 0.0:
        result["ratio_status"] = "zero_peer_loss"
    else:
        ratio = a/b
        if isfinite(ratio):
            result.update(candidate_over_peer=ratio, ratio_status="descriptive_ratio")
        else:
            result["ratio_status"] = "nonfinite_ratio"
    if len(cells) >= review.MIN_CELLS:
        deltas = [_mean([x[2] for j, x in enumerate(cells) if j != i])
                  for i in range(len(cells))]
        result["leave_one_cell_out_delta_range"] = [min(deltas), max(deltas)]
    return result


def compare_with_repeat_reference(inventory, forecast_packet, records, *,
                                  expected_review_sha256,
                                  expected_source_sha256,
                                  expected_holdout_sha256,
                                  expected_forecast_sha256):
    """Report matched losses, not a fit gate or evidence of biological admissibility.

    Trusted expected pins must come from separate completed reviews before any
    outcome access. Binding a digest is not a provenance or authorization check.
    No event times, source keys or private digests leave this function.
    """
    review._review_binding(inventory, expected_review_sha256,
                           expected_source_sha256, expected_holdout_sha256)
    _require(inventory["stratum"] in STRATA
             and inventory["scoring_horizon_ms"] == event.HORIZON_MS,
             "only separately declared 1 s square strata supported")
    coverage, group_exclusions, repeat_exclusions, expected, groups, pair_budget = (
        review._review_inventory(inventory))
    forecasts, abstention_reasons = _forecast_packet(
        forecast_packet, expected, inventory, expected_review_sha256,
        expected_source_sha256, expected_holdout_sha256, expected_forecast_sha256)
    # Only after checking the externally locked candidate packet join outcomes.
    observed = review._match_records(records, expected, groups)
    coverage["reference_cells"] = len({cell for cell, _ in groups})
    coverage["reference_pairs"] = pair_budget
    counts = Counter(dict.fromkeys((
        "predicted_targets", "abstained_targets", "observed_silent",
        "observed_firing", "firing_without_peer_firing",
        "conditional_eligible_targets", "conditional_missing_forecast",
        "conditional_zero_candidate_event_mass", "conditional_scored_targets"), 0))
    collected = {name: defaultdict(list) for name in METRICS}
    for cell, keys in groups:
        per_group = {name: [] for name in METRICS}
        firing = sum(bool(observed[key]) for key in keys)
        for key in keys:
            y = observed[key]
            counts["observed_firing" if y else "observed_silent"] += 1
            eligible = bool(y) and firing >= 2
            if y:
                counts["conditional_eligible_targets" if eligible else
                       "firing_without_peer_firing"] += 1
            forecast = forecasts[key]
            if forecast is None:
                counts["abstained_targets"] += 1
                if eligible:
                    counts["conditional_missing_forecast"] += 1
                continue
            counts["predicted_targets"] += 1
            peer = _peer_forecasts([observed[k] for k in keys if k != key])
            candidate_losses = _score(*forecast, y)
            peer_losses = _score(*peer, y)
            for name in METRICS[:3]:
                per_group[name].append((candidate_losses[name], peer_losses[name]))
            if eligible:
                conditional = _conditional(forecast[0])
                if conditional is None:
                    counts["conditional_zero_candidate_event_mass"] += 1
                    continue
                peer_conditional = _conditional(peer[0])
                _require(peer_conditional is not None, "conditional peer support differs")
                a = conditional.score(y[0], observed_ms=event.HORIZON_MS)
                b = peer_conditional.score(y[0], observed_ms=event.HORIZON_MS)
                per_group[METRICS[3]].append((
                    event.HORIZON_MS*a["first_event_ibs"],
                    event.HORIZON_MS*b["first_event_ibs"]))
                counts["conditional_scored_targets"] += 1
        for name, rows in per_group.items():
            if rows:
                collected[name][cell].append((
                    _mean([a for a, _ in rows]), _mean([b for _, b in rows]),
                    _mean([a-b for a, b in rows]), len(rows)))
    _require(counts["predicted_targets"] + counts["abstained_targets"]
             == coverage["reference_repeats"]
             == counts["observed_silent"] + counts["observed_firing"],
             "forecast or observation denominator differs")
    _require(counts["abstained_targets"] == sum(abstention_reasons.values())
             and counts["observed_firing"] == counts["firing_without_peer_firing"]
                 + counts["conditional_eligible_targets"]
             and counts["conditional_eligible_targets"] ==
                 counts["conditional_missing_forecast"]
                 + counts["conditional_zero_candidate_event_mass"]
                 + counts["conditional_scored_targets"],
             "conditional or abstention denominator differs")
    return {
        "schema": "prospective_repeat_comparison_report_v1",
        "status": "descriptive_matched_reference_only",
        "stratum": inventory["stratum"], "scoring_horizon_ms": event.HORIZON_MS,
        "eligibility_basis": "externally_reviewed_pins_bound_not_independently_verified",
        "peer_reference": "heldout_leave_one_repeat_out_not_deployable_control",
        "ratio_semantics": "aggregate_matched_loss_ratio_not_a_pass_criterion",
        "uncertainty_semantics": "cell_deletion_descriptive_sensitivity_not_ci",
        "biological_admissibility_inferred": False, "donor_independence_inferred": False,
        "targets_independent": False, "fit_or_gate_changed": False,
        "coverage": dict(coverage), "target_coverage": dict(counts),
        "reviewed_group_exclusion_reasons": dict(group_exclusions),
        "reviewed_repeat_exclusion_reasons": dict(repeat_exclusions),
        "forecast_abstention_reasons": dict(abstention_reasons),
        "metrics": {name: _summary(collected[name]) for name in METRICS},
    }
