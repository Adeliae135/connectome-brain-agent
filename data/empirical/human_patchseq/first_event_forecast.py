"""Prospective distribution of the first spike within a complete 1 s sweep.

Input current is the existing integer level key (1/1000 pA); milliseconds
are relative to stimulus onset. None means no detected event through 1 s,
never a truncated observation. This is not a replacement for AdEx gates.
"""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from math import fsum, isfinite
from numbers import Integral, Real

from .count_distribution import _level

HORIZON_MS = 1000.0
MAX_BRACKET_KEY = 10_000  # 10 pA; fixed dense near-onset subgroup only


def _sweep(value):
    if isinstance(value, bool) or not isinstance(value, Integral) or value < 0:
        raise ValueError("invalid sweep")
    return int(value)


def _complete(value):
    if (isinstance(value, bool) or not isinstance(value, Real)
            or not isfinite(value) or value < HORIZON_MS):
        raise ValueError("incomplete observation: do not score as silence")


def _latency(value):
    if value is None:
        return None
    if (isinstance(value, bool) or not isinstance(value, Real)
            or not isfinite(value) or not 0 <= value <= HORIZON_MS):
        raise ValueError("invalid first-event time")
    return float(value)


@dataclass(frozen=True)
class TrainingFirstEvent:
    level_key: int
    sweep_number: int
    first_ms: float | None
    observed_ms: float


@dataclass(frozen=True)
class Query:
    level_key: int
    sweep_number: int
    adex_first_ms: float | None


@dataclass(frozen=True)
class Distribution:
    # Silence is its own category, not an imputed event at the endpoint.
    events: tuple[tuple[float, float], ...]
    silent_mass: float

    def __post_init__(self):
        times = [_latency(t) for t, _ in self.events]
        if any(t is None for t in times) or times != sorted(set(times)):
            raise ValueError("unordered or duplicate event times")
        weights = [w for _, w in self.events]
        if (any(isinstance(w, bool) or not isfinite(w) or w <= 0 for w in weights)
                or isinstance(self.silent_mass, bool) or not isfinite(self.silent_mass)
                or not 0 <= self.silent_mass <= 1
                or abs(fsum(weights + [self.silent_mass])-1.0) > 1e-10):
            raise ValueError("invalid mass")

    def score(self, first_ms, *, observed_ms):
        """Exact time-normalized integral of Brier loss, plus endpoint Brier.

        Score only QC-accepted sweeps observed through 1,000 ms. Lower
        is better; 0 and silence are different observations. A miss does
        not silently disappear through conditional latency averaging.
        """
        _complete(observed_ms)
        y = _latency(first_ms)
        updates = dict(self.events)
        knots = sorted({0.0, HORIZON_MS, *updates, *([] if y is None else [y])})
        cumulative, terms = 0.0, []
        for left, right in zip(knots, knots[1:]):
            cumulative += updates.get(left, 0.0)
            terms.append((right-left)*(cumulative-float(y is not None and y<=left))**2)
        return {"first_event_ibs": fsum(terms)/HORIZON_MS,
                "any_event_brier": (1.0-self.silent_mass-float(y is not None))**2}


def _mixture(groups):
    masses = defaultdict(float)
    for rows, group_mass in groups:
        if not rows or not isfinite(group_mass) or not 0 < group_mass <= 1:
            raise ValueError("invalid group")
        for y in rows:
            masses[_latency(y)] += group_mass/len(rows)
    return Distribution(tuple(sorted((t, v) for t, v in masses.items() if t is not None)),
                        min(1.0, masses.get(None, 0.0)))


@dataclass(frozen=True)
class Fit:
    groups: tuple[tuple[int, tuple[float | None, ...]], ...]
    holdout: frozenset[int]
    training_ids: frozenset[int]

    def forecast(self, query):
        key = _level(query.level_key)
        if key not in self.holdout or _sweep(query.sweep_number) in self.training_ids:
            raise ValueError("not a disjoint heldout query")
        adex = _latency(query.adex_first_ms)
        groups = dict(self.groups)
        lo = max((k for k in groups if k < key), default=None)
        hi = min((k for k in groups if k > key), default=None)
        if lo is None or hi is None:
            return {"status":"out_of_bracket", "forecasts":{}}
        alpha = (key-lo)/(hi-lo)
        nearest = [k for k in (lo, hi) if abs(k-key)==min(key-lo, hi-key)]
        methods = {
            "deterministic_adex": _mixture([((adex,),1.0)]),
            "nearest_command": _mixture([(groups[k],1/len(nearest)) for k in nearest]),
            "bracket_interpolation": _mixture([(groups[lo],1-alpha),(groups[hi],alpha)]),
        }
        dense = (hi-lo <= MAX_BRACKET_KEY and len(groups[lo]) >= 2 and len(groups[hi]) >= 2
                 and all(t is None for t in groups[lo]) and all(t is not None for t in groups[hi]))
        return {"status":"forecast", "bracket_keys":(lo, hi),
                "dense_near_onset_training_bracket":dense, "forecasts":methods}


def fit(records, train_levels, heldout_levels):
    train = tuple(_level(k) for k in train_levels)
    hold = tuple(_level(k) for k in heldout_levels)
    if (len(train)<3 or not hold or len(set(train))!=len(train) or len(set(hold))!=len(hold)
            or set(train)&set(hold)):
        raise ValueError("invalid locked split")
    groups = defaultdict(list)
    ids = set()
    for row in records:
        _complete(row.observed_ms)
        k, i, t = _level(row.level_key), _sweep(row.sweep_number), _latency(row.first_ms)
        if k not in train or i in ids:
            raise ValueError("heldout or duplicate training record")
        ids.add(i)
        groups[k].append((i, t))
    if set(groups)!=set(train):
        raise ValueError("missing training level")
    return Fit(tuple((k,tuple(t for _,t in sorted(rows))) for k,rows in sorted(groups.items())),
               frozenset(hold), frozenset(ids))


def queries_from_adex(parameters, heldout_inputs, *, passive):
    """Replay the original trained AdEx as a point forecast, without outcomes.

    Only sweep number, command key, pre-stimulus holding and initial voltage
    are read. Never use post-stimulus voltage, events, or a heldout-fitted
    parameter. Source QC and the training-only fitter are separate stages.
    """
    from types import SimpleNamespace

    import numpy as np
    from . import additional_active as model

    rows = tuple(heldout_inputs)
    if not rows or model.DURATION_MS != HORIZON_MS:
        raise ValueError("missing queries or unexpected simulator horizon")
    safe = [SimpleNamespace(level_key=_level(r.level_key), holding_pA=r.holding_pA,
                            initial_mV=r.initial_mV) for r in rows]
    params = np.asarray(parameters, dtype=np.float64)
    if params.shape != (len(model.NAMES),):
        raise ValueError("expected one trained AdEx")
    counts, first, *_ = model.simulate(params[None, :], safe, passive=passive)
    result = []
    for row, count, time in zip(rows, counts[0], first[0], strict=True):
        if (count == 0 and not np.isnan(time)) or (count > 0 and not np.isfinite(time)):
            raise ValueError("inconsistent point forecast")
        result.append(Query(_level(row.level_key), _sweep(row.sweep_number),
                            None if count == 0 else _latency(time)))
    return result


def predict_batch(calibration, queries):
    """Freeze every query forecast before any heldout response is scored."""
    result = {}
    for query in queries:
        i = _sweep(query.sweep_number)
        if i in result:
            raise ValueError("duplicate heldout query")
        result[i] = (_level(query.level_key), calibration.forecast(query))
    if not result or {k for k, _ in result.values()} != calibration.holdout:
        raise ValueError("incomplete heldout level inventory")
    return result


def score_batch(predictions, observations):
    """Score exactly paired records; no silent dropping or exposure weighting.

    Return per-cell means with equal weight per current level, and level
    and sweep coverage for both predeclared scopes. Cross-cell weighting
    is left to the frozen experiment report.
    """
    actual = {}
    for row in observations:
        i = _sweep(row.sweep_number)
        if i in actual or i not in predictions or _level(row.level_key) != predictions[i][0]:
            raise ValueError("duplicate or mismatched heldout observation")
        _complete(row.observed_ms)
        actual[i] = (_latency(row.first_ms), row.observed_ms)
    if not predictions or set(actual) != set(predictions):
        raise ValueError("incomplete heldout observations")
    result = {}
    for scope in ("all_bracketed", "dense_near_onset"):
        scores = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
        n = fired = 0
        for i, (k,pred) in predictions.items():
            if pred["status"] != "forecast" or (scope == "dense_near_onset" and
                                                 not pred["dense_near_onset_training_bracket"]):
                continue
            n += 1
            fired += int(actual[i][0] is not None)
            for name, dist in pred["forecasts"].items():
                for metric,v in dist.score(actual[i][0], observed_ms=actual[i][1]).items():
                    scores[name][metric][k].append(v)
        by_method = {name:{metric:fsum(fsum(v)/len(v) for v in levels.values())/len(levels)
                           for metric,levels in metrics.items()} for name,metrics in scores.items()}
        levels = {k for metrics in scores.values() for grouped in metrics.values() for k in grouped}
        result[scope] = {"scored_sweeps":n, "scored_levels":len(levels),
                         "observed_event_sweeps":fired, "observed_silent_sweeps":n-fired, "means":by_method or None}
    return {"heldout_sweeps":len(actual), "heldout_levels":len({k for k, _ in predictions.values()}),
            "out_of_bracket":sum(p["status"]=="out_of_bracket" for _,p in predictions.values()),
            "scopes":result}

def summarize_cohort(pinned_ids, file_results):
    """Include every precommitted file, including documented ineligible ones.

    file_results maps each source UUID to the score_batch result for its one
    accepted cell, or None when upstream observation, identity, or QC fails.
    Never pool repeated sweeps as if they were independent cells.
    """
    ids = tuple(pinned_ids)
    if not ids or len(ids) != len(set(ids)) or set(file_results) != set(ids):
        raise ValueError("missing, duplicate or unexpected cohort file")
    result = {}
    for scope in ("all_bracketed", "dense_near_onset"):
        scored = [v["scopes"][scope] for v in file_results.values()
                  if v is not None and v["scopes"][scope]["means"] is not None]
        if not scored:
            result[scope] = {"scorable_files": 0, "means": None,
                             "paired_ibs_wins": None, "decision": "insufficient"}
            continue
        names = ("deterministic_adex", "nearest_command", "bracket_interpolation")
        metrics = ("first_event_ibs", "any_event_brier")
        means = {name: {metric: fsum(c["means"][name][metric] for c in scored)/len(scored)
                        for metric in metrics} for name in names}
        a = means["bracket_interpolation"]
        wins = {ctrl: sum(c["means"]["bracket_interpolation"]["first_event_ibs"]
                          < c["means"][ctrl]["first_event_ibs"] for c in scored)
                for ctrl in names[:2]}
        # An all-silent (or all-firing) scope cannot validate a transition.
        adequate = (len(scored) >= 3 and sum(c["observed_event_sweeps"] > 0 for c in scored) >= 2
                    and sum(c["observed_silent_sweeps"] > 0 for c in scored) >= 2)
        meets = all(means[n]["first_event_ibs"] > 0.0
                    and a["first_event_ibs"] <= .9 * means[n]["first_event_ibs"]
                    and a["any_event_brier"] <= means[n]["any_event_brier"]
                    and wins[n] > len(scored)/2 for n in names[:2])
        result[scope] = {"scorable_files": len(scored), "means": means, "paired_ibs_wins": wins,
                         "decision": "insufficient" if not adequate else
                                     ("forecast_only_gate_met" if meets else "forecast_only_gate_not_met")}
    return {"pinned_files":len(ids), "qc_or_identity_ineligible_files":sum(v is None for v in file_results.values()),
            "scopes": result}
