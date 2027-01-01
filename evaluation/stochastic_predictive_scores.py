"""Prospective scores for frozen, equal-weight predictive ensembles.

Pure CPU arithmetic; no model fit, simulator, I/O, RNG or legacy admission.
The caller must separately verify command/axis/QC/held identities, freeze
model-only forecasts before outcomes, and establish independent draw custody.
Distinct draw keys are an identity guard, not proof of statistical independence.
An empirical score describes the issued finite distribution; a fair score
estimates the population score for independent identically distributed draws.
Neither label establishes biological stochasticity or model qualification.
"""
from __future__ import annotations

from bisect import bisect_right
from collections import Counter, defaultdict
from dataclasses import dataclass
from hashlib import sha256
import struct
from math import fsum, isfinite, sqrt

# Computational limits only: fail, never silently truncate/decimate.
MAX_MEMBERS = 256
MAX_WINDOWS = 64
MAX_TICKS = 2_000_000
MAX_INDEX = (1 << 53) - 1
MAX_VALUES = 4_000_000
MAX_EVENTS = 10_000
MAX_TOTAL_EVENTS = 1_000_000
MAX_SWEEPS = 1024
MAX_ROSTER_AXIS_POINTS = 16_000_000
MIN_REPEATS = 4

VOLTAGE_METRICS = (
    "voltage_crps_empirical_mV", "voltage_crps_fair_mV",
    "voltage_mean_bias_mV", "voltage_rmse_of_mean_mV",
    "voltage_root_expected_mse_mV",
    "coverage_50", "width_50_mV", "coverage_80", "width_80_mV",
    "coverage_95", "width_95_mV",
)
EVENT_METRICS = (
    "count_rps_empirical", "count_crps_fair",
    "first_brier_empirical", "first_brier_fair",
    "no_fire_brier_empirical", "no_fire_brier_fair",
    "bin_event_brier_empirical", "bin_event_brier_fair",
)
METRICS = VOLTAGE_METRICS + EVENT_METRICS
# Central empirical intervals: inverse CDF / nearest rank (no interpolation).
# Inclusive endpoints; exact rational probabilities.
INTERVALS = ((1, 4, 3, 4), (1, 10, 9, 10), (1, 40, 39, 40))


class ScoreError(ValueError):
    """Invalid, incomplete, excessive or nonfinite scoring input."""


def _need(ok, reason):
    if not ok:
        raise ScoreError(reason)


def _key(value):
    return (type(value) is str and 0 < len(value) <= 256
            and value == value.strip() and value.isascii() and value.isprintable())


def _digest(value):
    return (type(value) is str and len(value) == 64
            and all(c in "0123456789abcdef" for c in value))


def _number(value):
    _need(type(value) in (int, float), "voltage_or_score_type")
    try:
        out = float(value)
    except (OverflowError, ValueError):
        raise ScoreError("nonfinite_voltage_or_score") from None
    _need(isfinite(out), "nonfinite_voltage_or_score")
    _need(type(value) is not int or int(out) == value, "lossy_integer_voltage_or_score")
    return out


def _finite(value):
    _need(isfinite(value), "nonfinite_arithmetic")
    return value


def _mean(values):
    values = tuple(values)
    _need(bool(values), "empty_mean")
    try:
        return _finite(fsum(x / len(values) for x in values))
    except (OverflowError, ValueError):
        raise ScoreError("nonfinite_mean") from None


@dataclass(frozen=True)
class EnsembleDesign:
    # "point" = a deterministic point mass, exactly one member.
    # "independent" = equally weighted i.i.d. draws, at least two.
    kind: str
    draw_keys: tuple[str, ...]


@dataclass(frozen=True)
class WindowSpec:
    key: str
    start_tick: int
    stop_tick: int
    voltage_ticks: tuple[int, ...]
    bin_width_ticks: int


@dataclass(frozen=True)
class ForecastWindow:
    spec: WindowSpec
    voltage_mV: tuple[tuple[float, ...], ...]  # member-major
    event_ticks: tuple[tuple[int, ...], ...]  # same member order


@dataclass(frozen=True)
class ObservedWindow:
    spec: WindowSpec
    voltage_mV: tuple[float, ...]
    event_ticks: tuple[int, ...]


@dataclass(frozen=True)
class FrozenForecast:
    cell_key: str
    condition_key: str
    sweep_key: str
    design: EnsembleDesign
    windows: tuple[ForecastWindow, ...]

    @property
    def key(self):
        return self.cell_key, self.condition_key, self.sweep_key


@dataclass(frozen=True)
class HeldObservation:
    cell_key: str
    condition_key: str
    sweep_key: str
    windows: tuple[ObservedWindow, ...]

    @property
    def key(self):
        return self.cell_key, self.condition_key, self.sweep_key


@dataclass(frozen=True)
class WindowScore:
    spec: WindowSpec
    observed_count: int
    no_fire_probability: float
    metrics: tuple[tuple[str, float], ...]


@dataclass(frozen=True)
class SweepScore:
    key: tuple[str, str, str]
    design: EnsembleDesign
    forecast_sha256: str
    observation_sha256: str
    windows: tuple[WindowScore, ...]
    metrics: tuple[tuple[str, float], ...]


def _design(design):
    _need(type(design) is EnsembleDesign and type(design.kind) is str
          and type(design.draw_keys) is tuple, "invalid_ensemble_design")
    m = len(design.draw_keys)
    _need((design.kind == "point" and m == 1)
          or (design.kind == "independent" and 2 <= m <= MAX_MEMBERS),
          "invalid_member_count_or_kind")
    _need(all(_digest(x) for x in design.draw_keys)
          and len(set(design.draw_keys)) == m, "invalid_or_duplicate_draw_key")
    return m


def _ticks(values, lower, upper, maximum):
    _need(type(values) is tuple and len(values) <= maximum, "invalid_tick_collection")
    previous = lower - 1
    for tick in values:
        _need(type(tick) is int and previous < tick < upper,
              "tick_order_or_support")
        previous = tick


def _spec(spec):
    _need(type(spec) is WindowSpec and _key(spec.key), "invalid_window_spec")
    start, stop, width = spec.start_tick, spec.stop_tick, spec.bin_width_ticks
    _need(type(start) is int and type(stop) is int and type(width) is int
          and 0 <= start < stop <= MAX_INDEX and stop - start <= MAX_TICKS
          and 0 < width <= stop - start and (stop - start) % width == 0,
          "invalid_horizon_or_bin_width")
    _ticks(spec.voltage_ticks, start, stop, MAX_TICKS)


def _forecast_dimensions(forecast):
    _need(type(forecast) is FrozenForecast
          and all(_key(x) for x in forecast.key), "invalid_forecast_identity")
    m = _design(forecast.design)
    _need(type(forecast.windows) is tuple
          and 0 < len(forecast.windows) <= MAX_WINDOWS, "invalid_window_roster")
    seen = set()
    previous_stop = -1
    values = events = ticks = voltage_windows = 0
    for f in forecast.windows:
        _need(type(f) is ForecastWindow, "invalid_forecast_window")
        _spec(f.spec)
        _need(f.spec.key not in seen and f.spec.start_tick >= previous_stop,
              "window_identity_or_overlap")
        seen.add(f.spec.key)
        previous_stop = f.spec.stop_tick
        ticks += f.spec.stop_tick - f.spec.start_tick
        n = len(f.spec.voltage_ticks)
        voltage_windows += int(n > 0)
        values += (m + 1) * n  # reserve the exactly aligned observation too
        _need(type(f.voltage_mV) is tuple and type(f.event_ticks) is tuple
              and len(f.voltage_mV) == len(f.event_ticks) == m,
              "forecast_dimensions")
        for v, e in zip(f.voltage_mV, f.event_ticks):
            _need(type(v) is tuple and len(v) == n
                  and type(e) is tuple and len(e) <= MAX_EVENTS, "member_dimensions")
            events += len(e)
        _need(values <= MAX_VALUES and events <= MAX_TOTAL_EVENTS
              and ticks <= MAX_TICKS, "scoring_resource_limit")
    _need(voltage_windows > 0, "no_predeclared_voltage_support")
    return m, events


def _uint(h, value):
    h.update(struct.pack(">Q", value))


def _text(h, value):
    encoded = value.encode("ascii")
    _uint(h, len(encoded))
    h.update(encoded)


def _spec_digest(h, spec):
    _text(h, spec.key)
    for value in (spec.start_tick, spec.stop_tick, spec.bin_width_ticks, len(spec.voltage_ticks)):
        _uint(h, value)
    for tick in spec.voltage_ticks:
        _uint(h, tick)


def _row_digest(h, spec, v, e):
    _uint(h, len(v))
    for x in v:
        h.update(struct.pack(">d", _number(x)))
    _ticks(e, spec.start_tick, spec.stop_tick, MAX_EVENTS)
    _uint(h, len(e))
    for tick in e:
        _uint(h, tick)


def forecast_sha256(forecast: FrozenForecast) -> str:
    """Model-only freeze witness, to be independently pinned before held access.

    Canonical ASCII keys, big-endian length-prefixed uint64 and finite float64
    values (including signed zero). This is content binding, not authorization.
    """
    m, _ = _forecast_dimensions(forecast)
    h = sha256(b"stochastic_predictive_forecast_v1\0")
    for key in forecast.key + (forecast.design.kind,):
        _text(h, key)
    _uint(h, m)
    for key in forecast.design.draw_keys:
        _text(h, key)
    _uint(h, len(forecast.windows))
    for f in forecast.windows:
        _spec_digest(h, f.spec)
        for v, e in zip(f.voltage_mV, f.event_ticks):
            _row_digest(h, f.spec, v, e)
    return h.hexdigest()


def _observation_sha256(forecast, observation, forecast_events):
    _need(type(observation) is HeldObservation
          and all(_key(x) for x in observation.key)
          and forecast.key == observation.key, "sweep_identity_mismatch")
    _need(type(observation.windows) is tuple
          and len(forecast.windows) == len(observation.windows), "incomplete_window_roster")
    events = forecast_events
    # Match the whole exact observation roster before reading numeric payload.
    for f, o in zip(forecast.windows, observation.windows):
        _need(type(o) is ObservedWindow, "invalid_observed_window")
        _spec(o.spec)
        _need(f.spec == o.spec, "window_identity_mismatch")
        _need(type(o.voltage_mV) is tuple and len(o.voltage_mV) == len(f.spec.voltage_ticks),
              "observed_voltage_dimensions")
        _need(type(o.event_ticks) is tuple and len(o.event_ticks) <= MAX_EVENTS,
              "observed_event_dimensions")
        events += len(o.event_ticks)
        _need(events <= MAX_TOTAL_EVENTS, "scoring_resource_limit")
    h = sha256(b"stochastic_predictive_observation_v1\0")
    for key in observation.key:
        _text(h, key)
    _uint(h, len(observation.windows))
    for o in observation.windows:
        _spec_digest(h, o.spec)
        _row_digest(h, o.spec, o.voltage_mV, o.event_ticks)
    return h.hexdigest()


def _risk(mismatch, m):
    """Empirical and i.i.d.-fair Bernoulli Brier integrands."""
    _need(type(mismatch) is int and 0 <= mismatch <= m, "invalid_cdf_count")
    issued = (mismatch / m) ** 2
    fair = issued if m == 1 else mismatch * (mismatch - 1) / (m * (m - 1))
    return issued, fair


def _cdf_scores(ordered, observed):
    """Integral of Brier risk over the CDF axis, using nonnegative gaps.

    Integer-valued support yields the discrete RPS (unnormalized count units).
    The fair form equals E|X-y|-0.5 E|X-X'| estimated by distinct-member
    pair averaging. No count-range allocation or quadratic pair expansion.
    """
    m = len(ordered)
    edges = sorted(set(ordered + (observed,)))
    empirical, fair = [], []
    for left, right in zip(edges, edges[1:]):
        below = bisect_right(ordered, left)
        miss = m - below if left >= observed else below
        p, q = _risk(miss, m)
        gap = _finite(right - left)
        empirical.append(_finite(gap * p))
        fair.append(_finite(gap * q))
    try:
        return _finite(fsum(empirical)), _finite(fsum(fair))
    except (OverflowError, ValueError):
        raise ScoreError("nonfinite_cdf_integral") from None


def _integer_cdf_scores(ordered, observed, normalizer=1):
    """Exact integer CDF integral numerator, with one final division."""
    m = len(ordered)
    edges = sorted(set(ordered + (observed,)))
    issued = fair = 0
    for left, right in zip(edges, edges[1:]):
        below = bisect_right(ordered, left)
        miss = m - below if left >= observed else below
        length = right - left
        issued += length * miss * miss
        fair += length * miss * (miss - 1)
    p = issued / (m * m * normalizer)
    q = p if m == 1 else fair / (m * (m - 1) * normalizer)
    return p, q


class _Average:
    """Compensated fixed-denominator streaming mean, without tick arrays."""
    def __init__(self, n):
        self.n = n
        self.total = self.correction = 0.0

    def add(self, value):
        value = _finite(value)
        delta = _finite(value / self.n - self.correction)
        new = _finite(self.total + delta)
        self.correction = _finite((new - self.total) - delta)
        self.total = new


def _nearest_rank(ordered, numerator, denominator):
    # CDF inverse: position ceil(M*p), 1-based and inclusive.
    return ordered[(len(ordered) * numerator + denominator - 1) // denominator - 1]


def _voltage_scores(f, o):
    n = len(f.spec.voltage_ticks)
    if not n:
        return ()
    # CRPS, bias, squared errors, and each interval's coverage and width.
    acc = [_Average(n) for _ in VOLTAGE_METRICS]
    coverage = [0, 0, 0]
    for i in range(n):
        y = float(o.voltage_mV[i])
        x = tuple(sorted(float(v[i]) for v in f.voltage_mV))
        issued, fair = _cdf_scores(x, y)
        # Average residuals, not absolute voltages then subtraction. This
        # preserves exact zero for every identical draw and observation.
        residuals = tuple(_finite(z - y) for z in x)
        bias = _mean(residuals)
        sq_mean = _finite(bias * bias)
        sq_paths = _mean(_finite(z * z) for z in residuals)
        vals = [issued, fair, bias, sq_mean, sq_paths]
        for j, (ln, ld, un, ud) in enumerate(INTERVALS):
            lo = _nearest_rank(x, ln, ld)
            hi = _nearest_rank(x, un, ud)
            coverage[j] += int(lo <= y <= hi)
            vals.extend((0., _finite(hi - lo)))
        for a, value in zip(acc, vals):
            a.add(value)
    values = [a.total for a in acc]
    values[3] = sqrt(values[3])
    values[4] = sqrt(values[4])
    for j, count in enumerate(coverage):
        values[5 + 2 * j] = count / n
    return tuple(zip(VOLTAGE_METRICS, values))


def _event_scores(f, o, m):
    start, stop, width = f.spec.start_tick, f.spec.stop_tick, f.spec.bin_width_ticks
    counts = tuple(sorted(len(e) for e in f.event_ticks))
    count_scores = _integer_cdf_scores(counts, len(o.event_ticks))
    # Time is integer native ticks. Empty events map to a censoring sentinel
    # at stop, not a realized spike. The CDF is evaluated at start..stop-1.
    firsts = tuple(sorted(e[0] if e else stop for e in f.event_ticks))
    observed_first = o.event_ticks[0] if o.event_ticks else stop
    first_scores = _integer_cdf_scores(firsts, observed_first, stop - start)
    absent = sum(not e for e in f.event_ticks)
    nofire_scores = _risk(m - absent if not o.event_ticks else absent, m)
    # Fixed nonoverlapping bins, occupancy not spike count. All unseen
    # empty bins contribute zero; divide by the full prespecified bin count.
    occupied = Counter()
    for e in f.event_ticks:
        occupied.update({(t - start) // width for t in e})
    actual = {(t - start) // width for t in o.event_ticks}
    bins = (stop - start) // width
    issued = fair = 0
    for j in occupied.keys() | actual:
        miss = m - occupied[j] if j in actual else occupied[j]
        issued += miss * miss
        fair += miss * (miss - 1)
    p = issued / (m * m * bins)
    q = p if m == 1 else fair / (m * (m - 1) * bins)
    values = count_scores + first_scores + nofire_scores + (p, q)
    return tuple(zip(EVENT_METRICS, values)), absent / m


def score_sweep(forecast: FrozenForecast, observation: HeldObservation,
                *, expected_forecast_sha256: str) -> SweepScore:
    """One fixed sweep: equal weight per prespecified window, not per tick.

    The caller must already have an independently reviewed prediction freeze
    and admissible held observation. This function never admits access.
    """
    _need(_digest(expected_forecast_sha256)
          and forecast_sha256(forecast) == expected_forecast_sha256,
          "forecast_differs_from_external_freeze")
    m, forecast_events = _forecast_dimensions(forecast)
    observed_sha = _observation_sha256(forecast, observation, forecast_events)
    windows = []
    try:
        for f, o in zip(forecast.windows, observation.windows):
            metrics = _voltage_scores(f, o)
            event_metrics, absent = _event_scores(f, o, m)
            windows.append(WindowScore(f.spec, len(o.event_ticks), absent,
                                       metrics + event_metrics))
    except (OverflowError, ArithmeticError) as exc:
        raise ScoreError("nonfinite_score_arithmetic") from exc
    metrics = _sweep_metrics(windows)
    return SweepScore(forecast.key, forecast.design, expected_forecast_sha256,
                      observed_sha, tuple(windows), metrics)


def _sweep_metrics(windows):
    rows = [dict(w.metrics) for w in windows]
    return tuple((name, _mean(r[name] for r in rows if name in r)) for name in METRICS)


def _metric_tuple(metrics, schema):
    _need(type(metrics) is tuple and len(metrics) == len(schema)
          and all(type(r) is tuple and len(r) == 2 and type(r[0]) is str for r in metrics)
          and tuple(r[0] for r in metrics) == schema, "metric_schema")
    for _, value in metrics:
        _number(value)


def _check_scored_windows(windows, m):
    _need(type(windows) is tuple and 0 < len(windows) <= MAX_WINDOWS,
          "invalid_scored_window_roster")
    seen = set()
    previous_stop = -1
    has_voltage = False
    ticks = points = 0
    for w in windows:
        _need(type(w) is WindowScore, "invalid_scored_window")
        _spec(w.spec)
        _need(w.spec.key not in seen and w.spec.start_tick >= previous_stop,
              "window_identity_or_overlap")
        seen.add(w.spec.key)
        previous_stop = w.spec.stop_tick
        ticks += w.spec.stop_tick - w.spec.start_tick
        points += len(w.spec.voltage_ticks)
        _need(ticks <= MAX_TICKS and (m + 1) * points <= MAX_VALUES,
              "scored_window_resource_limit")
        _need(type(w.observed_count) is int and 0 <= w.observed_count <= MAX_EVENTS
              and type(w.no_fire_probability) is float
              and any(w.no_fire_probability == i / m for i in range(m + 1)),
              "invalid_scored_event_summary")
        has_voltage |= bool(w.spec.voltage_ticks)
        schema = METRICS if w.spec.voltage_ticks else EVENT_METRICS
        _metric_tuple(w.metrics, schema)
    _need(has_voltage, "no_predeclared_voltage_support")
    return tuple(w.spec for w in windows)


def _roster(scores, expected):
    _need(type(scores) is tuple and type(expected) is tuple
          and 0 < len(scores) == len(expected) <= MAX_SWEEPS, "invalid_sweep_roster")
    _need(all(type(k) is tuple and len(k) == 3
              and all(_key(x) for x in k) for k in expected), "invalid_sweep_key")
    _need(len(set(expected)) == len(expected)
          and len({k[2] for k in expected}) == len(expected), "duplicate_planned_sweep")
    by_key, support, groups = {}, {}, Counter()
    ensemble = None
    axis_points = 0
    for s in scores:
        _need(type(s) is SweepScore and type(s.key) is tuple and len(s.key) == 3
              and all(_key(x) for x in s.key) and s.key not in by_key,
              "invalid_or_duplicate_actual_sweep")
        m = _design(s.design)
        signature = (s.design.kind, m)
        if ensemble is None:
            ensemble = signature
        _need(ensemble == signature, "mixed_ensemble_design")
        _need(_digest(s.forecast_sha256) and _digest(s.observation_sha256),
              "missing_score_binding")
        specs = _check_scored_windows(s.windows, m)
        axis_points += sum(len(spec.voltage_ticks) for spec in specs)
        _need(axis_points <= MAX_ROSTER_AXIS_POINTS, "roster_resource_limit")
        group = s.key[:2]
        _need(support.setdefault(group, specs) == specs, "repeat_support_mismatch")
        groups[group] += 1
        _metric_tuple(s.metrics, METRICS)
        _need(s.metrics == _sweep_metrics(s.windows), "scored_summary_mismatch")
        by_key[s.key] = s
    _need(set(by_key) == set(expected), "incomplete_exact_sweep_roster")
    _need(all(n >= MIN_REPEATS for n in groups.values()), "insufficient_repeat_roster")
    return by_key


def summarize_sweeps(scores: tuple[SweepScore, ...], expected: tuple[tuple[str, str, str], ...]):
    """Descriptive whole-sweep means: equal repeat, command, then cell weight.

    A minimum of four independent repeats per cell/command is a roster
    requirement, not proof of independence, calibration or population validity.
    No confidence interval, hypothesis test or sample-level pseudo-replication.
    """
    by_key = _roster(scores, expected)
    grouped = defaultdict(list)
    for key in sorted(by_key):
        grouped[key[:2]].append(dict(by_key[key].metrics))
    conditions = []
    cells = defaultdict(list)
    for group, rows in sorted(grouped.items()):
        values = {name: _mean(r[name] for r in rows) for name in METRICS}
        conditions.append({"cell": group[0], "condition": group[1],
                           "sweeps": len(rows), "means": values})
        cells[group[0]].append(values)
    cell_rows = []
    for cell, rows in sorted(cells.items()):
        values = {name: _mean(r[name] for r in rows) for name in METRICS}
        cell_rows.append({"cell": cell, "conditions": len(rows), "means": values})
    overall = {name: _mean(r["means"][name] for r in cell_rows) for name in METRICS}
    return {"status": "descriptive_only_no_biological_admission",
            "sweeps": len(by_key), "conditions": conditions, "cells": cell_rows,
            "equal_cell_means": overall}


def paired_sweep_differences(candidate, baseline, expected):
    """Candidate minus baseline on the exact same support, one row per sweep.

    No automatic winning/promotion rule. Coverage/bias deltas are descriptive
    and unlike loss deltas are not interpreted as lower-is-better.
    """
    c, b = _roster(candidate, expected), _roster(baseline, expected)
    rows = []
    for key in sorted(c):
        _need(tuple(w.spec for w in c[key].windows)
              == tuple(w.spec for w in b[key].windows)
              and c[key].observation_sha256 == b[key].observation_sha256,
              "paired_support_or_observation_mismatch")
        cm, bm = dict(c[key].metrics), dict(b[key].metrics)
        rows.append((key, tuple((name, _finite(cm[name] - bm[name])) for name in METRICS)))
    return tuple(rows)
