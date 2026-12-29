"""Descriptive, fixed-bin endpoint reliability for already frozen first-event forecasts.

Call only after the original prospective execution adapter verifies source,
QC, split and forecast lock. No fitting, prediction, raw-data access, or
change to the original proper-score/promotion gates occurs here.
"""
from __future__ import annotations

from bisect import bisect_right
from collections import defaultdict
from collections.abc import Mapping
from math import fsum, isclose, isfinite

from . import first_event_forecast as event

BIN_EDGES = (0.0, 0.25, 0.5, 0.75, 1.0)
METHODS = ("deterministic_adex", "nearest_command", "bracket_interpolation")
SCOPES = ("all_bracketed", "dense_near_onset")
_ARITHMETIC_TOL = 1e-12


def _require(ok, message):
    if not ok:
        raise ValueError(message)


def _validate_predictions(predictions):
    _require(isinstance(predictions, Mapping) and predictions,
             "missing frozen predictions")
    for sweep, (level, record) in predictions.items():
        event._sweep(sweep)
        event._level(level)
        _require(isinstance(record, Mapping), "malformed forecast")
        status = record.get("status")
        methods = record.get("forecasts")
        _require(isinstance(methods, Mapping), "missing forecast methods")
        if status == "out_of_bracket":
            _require(not methods and record.get("dense_near_onset_training_bracket", False) is False,
                     "malformed abstention")
            continue
        _require(status == "forecast" and set(methods) == set(METHODS),
                 "unknown status or methods")
        _require(type(record.get("dense_near_onset_training_bracket")) is bool,
                 "missing or malformed frozen scope")
        for dist in methods.values():
            _require(type(dist) is event.Distribution
                     and type(dist.events) is tuple
                     and all(type(v) is tuple for v in dist.events),
                     "expected immutable distribution")
            dist.__post_init__()


def _scope_rows(predictions, observed, scope):
    levels = defaultdict(list)
    for sweep, (level, pred) in predictions.items():
        if pred["status"] != "forecast":
            continue
        if scope == "dense_near_onset" and not pred["dense_near_onset_training_bracket"]:
            continue
        levels[level].append((sweep, pred["forecasts"], observed[sweep]))
    return levels


def _bin_index(p):
    _require(isfinite(p) and 0.0 <= p <= 1.0, "invalid endpoint probability")
    # All bins are [lo,hi), except the final bin includes 1.0.
    return bisect_right(BIN_EDGES[1:-1], p)


def _equal(a, b):
    return isclose(a, b, rel_tol=0.0, abs_tol=_ARITHMETIC_TOL)


def endpoint_reliability(pinned_ids, file_records):
    """Report aggregate calibration, not a pass/fail or a model change.

    file_records maps every pinned file to (restored prediction mapping,
    complete observation records) or None for an upstream QC/identity
    exclusion. This function cannot authenticate the preexisting forecast
    archive itself; the caller must first verify the original lock.
    Observations have the same sweep/level/latency/horizon interface as
    score_batch. Each cell, then level, then repeat gets equal weight.
    Aggregate outputs intentionally contain no file or sweep identifiers.
    """
    ids = tuple(pinned_ids)
    _require(ids and len(ids) == len(set(ids))
             and isinstance(file_records, Mapping) and set(file_records) == set(ids),
             "missing, duplicate or unexpected cohort file")
    scores, eligible = {}, {}
    for cell in ids:
        entry = file_records[cell]
        if entry is None:
            scores[cell] = None
            continue
        predictions, observations = entry
        _validate_predictions(predictions)
        rows = tuple(observations)
        # Reuse the existing pairing, complete-horizon and scoring rules.
        scores[cell] = event.score_batch(predictions, rows)
        observed = {row.sweep_number: float(row.first_ms is not None) for row in rows}
        eligible[cell] = {scope: _scope_rows(predictions, observed, scope)
                          for scope in SCOPES}

    # Existing scorer's independent aggregate is a conservation comparator;
    # its decisions and criteria are neither changed nor returned here.
    original = event.summarize_cohort(ids, scores)
    result = {}
    for scope in SCOPES:
        cells = {key: levels[scope] for key, levels in eligible.items() if levels[scope]}
        n_cells = len(cells)
        reference = original["scopes"][scope]
        _require(n_cells == reference["scorable_files"], "scope coverage differs")
        buckets = {name: [[] for _ in range(len(BIN_EDGES)-1)] for name in METHODS}
        fired_cells = silent_cells = scored_rows = scored_levels = 0
        for cell, levels in cells.items():
            outcomes = [y for rows in levels.values() for _, _, y in rows]
            scored_rows += len(outcomes)
            scored_levels += len(levels)
            fired_cells += int(any(y == 1.0 for y in outcomes))
            silent_cells += int(any(y == 0.0 for y in outcomes))
            for level, rows in levels.items():
                weight = 1.0 / (n_cells * len(levels) * len(rows))
                for _, distributions, y in rows:
                    for name in METHODS:
                        # Exactly the endpoint probability already used in score_batch.
                        p = 1.0 - distributions[name].silent_mass
                        buckets[name][_bin_index(p)].append((cell, level, weight, p, y))

        by_method = {}
        for name, bins in buckets.items():
            entries = []
            for i, bucket in enumerate(bins):
                weight = fsum(v[2] for v in bucket)
                brier_sum = fsum(w*(p-y)**2 for _, _, w, p, y in bucket)
                entries.append({
                    "lower": BIN_EDGES[i], "upper": BIN_EDGES[i+1],
                    "upper_inclusive": i == len(bins)-1,
                    "sweep_count": len(bucket),
                    "cell_level_count": len({(cell, level) for cell, level, *_ in bucket}),
                    "cell_count": len({cell for cell, *_ in bucket}),
                    "weight": weight,
                    "mean_predicted_probability": (
                        fsum(w*p for _, _, w, p, _ in bucket)/weight if weight else None),
                    "observed_event_fraction": (
                        fsum(w*y for _, _, w, _, y in bucket)/weight if weight else None),
                    "weighted_brier_contribution": brier_sum,
                })
            _require(sum(v["sweep_count"] for v in entries) == scored_rows,
                     "bin sweep coverage differs")
            _require(_equal(fsum(v["weight"] for v in entries), float(bool(n_cells))),
                     "bin weights do not conserve scope")
            brier = fsum(v["weighted_brier_contribution"] for v in entries)
            if n_cells:
                _require(_equal(brier, reference["means"][name]["any_event_brier"]),
                         "bin Brier does not conserve original score")
            else:
                _require(brier == 0.0, "empty scope has Brier contribution")
            by_method[name] = {"bins": entries, "endpoint_brier": brier if n_cells else None}

        result[scope] = {
            "scorable_files": n_cells, "scored_levels": scored_levels,
            "scored_sweeps": scored_rows,
            "files_without_scored_scope": len(eligible)-n_cells,
            "event_contributing_files": fired_cells, "silent_contributing_files": silent_cells,
            "limited_coverage": n_cells < 3 or fired_cells < 2 or silent_cells < 2,
            "methods": by_method,
        }

    return {
        "pinned_files": len(ids),
        "qc_or_identity_ineligible_files": sum(v is None for v in scores.values()),
        "heldout_sweeps_in_eligible_files": sum(v["heldout_sweeps"] for v in scores.values() if v is not None),
        "out_of_bracket_sweeps": sum(v["out_of_bracket"] for v in scores.values() if v is not None),
        "scope": "descriptive_endpoint_reliability_only",
        "scopes": result,
    }
