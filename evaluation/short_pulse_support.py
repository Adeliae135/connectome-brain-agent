"""Pure arithmetic for the proposed short-pulse support diagnostic.

Only fabricated, complete, integer-clock fixtures are supported here. There is
no file I/O, fitting, solver, biological admission or model-promotion API.
"""
from __future__ import annotations

from bisect import bisect_right
from dataclasses import dataclass
from math import isfinite, sqrt

from evaluation.joint_sweep_energy import WindowPlan

NS_PER_MS = 1_000_000
PULSE_NS = 8 * NS_PER_MS
PARTS = ("pre", "pulse1", "gap12", "pulse2", "gap23", "pulse3", "recovery")
MAX_SAMPLES = 100_000
MAX_RUNS = 2048


def _int(value, label):
    if type(value) is not int:
        raise ValueError(f"{label} must be an integer")
    return value


def _real(value):
    if type(value) not in (int, float):
        raise ValueError("voltage must be a finite real")
    try:
        v = float(value)
    except OverflowError as exc:
        raise ValueError("unrepresentable voltage") from exc
    if not isfinite(v):
        raise ValueError("nonfinite voltage")
    return v


@dataclass(frozen=True)
class PulseGrid:
    """Complete native grid starting at zero; ticks are integer nanoseconds."""

    fixture: str
    step_ns: int
    end_ns: int
    onsets_ns: tuple[int, int, int]
    include_terminal: bool
    event_cap: int = 64

    def __post_init__(self):
        if (type(self.fixture) is not str or not self.fixture.startswith("fabricated/")
                or not self.fixture[11:] or self.fixture != self.fixture.strip()
                or len(self.fixture) > 128):
            raise ValueError("expected a named fabricated fixture")
        if type(self.include_terminal) is not bool:
            raise ValueError("explicit boolean endpoint policy required")
        step = _int(self.step_ns, "sample period")
        end = _int(self.end_ns, "horizon")
        if step <= 0 or not 0 < end <= 60_000 * NS_PER_MS:
            raise ValueError("invalid grid or horizon")
        if type(self.onsets_ns) is not tuple or len(self.onsets_ns) != 3:
            raise ValueError("exactly three pulse onsets required")
        a, b, c = (_int(x, "onset") for x in self.onsets_ns)
        if not (0 < a and a + PULSE_NS <= b and b + PULSE_NS <= c
                and c + PULSE_NS < end):
            raise ValueError("need prebaseline, nonoverlapping pulses and recovery")
        if any(v % step for v in self.edges_ns):
            raise ValueError("every boundary must be on the native grid")
        if not 1 <= _int(self.event_cap, "event cap") <= 64:
            raise ValueError("invalid event cap")
        if self.sample_count > MAX_SAMPLES:
            raise ValueError("synthetic native grid exceeds capacity")

    @property
    def edges_ns(self):
        a, b, c = self.onsets_ns
        return (0, a, a + PULSE_NS, b, b + PULSE_NS, c, c + PULSE_NS, self.end_ns)

    @property
    def sample_count(self):
        return self.end_ns // self.step_ns + int(self.include_terminal)

    def joint_window_plan(self):
        """Optional #621 rank-vector view; not the proposed pulse-specific score."""
        edges = tuple(t / NS_PER_MS for t in dict.fromkeys(self.edges_ns))
        return WindowPlan(self.fixture, edges, self.event_cap, self.include_terminal)


@dataclass(frozen=True)
class Trace:
    grid: PulseGrid
    observed_through_ns: int
    voltage_mV: tuple[float, ...]
    events_ns: tuple[int, ...]


@dataclass(frozen=True)
class LegacyMasks:
    """Retained masks supplied by the original engine, never reconstructed here."""
    coarse_self: tuple[bool, ...]
    reference_self: tuple[bool, ...]
    joint: tuple[bool, ...]


def _trace(trace):
    if type(trace) is not Trace or type(trace.grid) is not PulseGrid:
        raise ValueError("expected a trace with exact frozen grid")
    grid = trace.grid
    if _int(trace.observed_through_ns, "observed horizon") != grid.end_ns:
        raise ValueError("incomplete or mismatched observation")
    if type(trace.voltage_mV) is not tuple or len(trace.voltage_mV) != grid.sample_count:
        raise ValueError("incomplete native voltage array")
    if type(trace.events_ns) is not tuple or len(trace.events_ns) > len(PARTS) * grid.event_cap:
        raise ValueError("invalid or excessive events")
    bins = [[] for _ in PARTS]
    previous = -1
    edges = grid.edges_ns
    for t in trace.events_ns:
        _int(t, "event tick")
        if not previous < t <= grid.end_ns or (not grid.include_terminal and t == grid.end_ns):
            raise ValueError("negative, duplicate, unordered or out-of-horizon event")
        i = min(len(PARTS) - 1, bisect_right(edges, t) - 1)
        if len(bins[i]) >= grid.event_cap:
            raise ValueError("declared per-part event cap exceeded")
        bins[i].append(t)
        previous = t
    return bins


def _append_interval(out, lo, hi):
    if lo >= hi:
        return
    if out and lo <= out[-1][1]:
        out[-1] = (out[-1][0], max(hi, out[-1][1]))
    else:
        out.append((lo, hi))


def _discord(coarse, ref, end):
    # Exact union of intervals where right-continuous cumulative counts differ.
    knots = sorted({0, end, *coarse, *ref})
    intervals = []
    for lo, hi in zip(knots, knots[1:]):
        if bisect_right(coarse, lo) != bisect_right(ref, lo):
            _append_interval(intervals, lo, hi)
    errors = None
    if len(coarse) == len(ref):
        by_rank = []
        errors = []
        for a, b in zip(coarse, ref, strict=True):
            _append_interval(by_rank, min(a, b), max(a, b))
            errors.append(abs(a - b))
        if by_rank != intervals:
            raise ArithmeticError("rank intervals disagree with cumulative owners")
    return tuple(intervals), errors


class _Errors:
    """Scaled accumulation of same-time errors, including signed coarse excursions."""

    def __init__(self):
        self.n = 0
        self.scale = 0.0
        self.ssq = 0.0

    def add(self, e):
        self.n += 1
        a = abs(e)
        if a > self.scale:
            self.ssq = 1.0 + self.ssq * (self.scale / a) ** 2
            self.scale = a
        elif a:
            self.ssq += (a / self.scale) ** 2

    def report(self, denominator):
        return {"n": self.n, "coverage": self.n / denominator,
                "rmse_mV": self.scale * sqrt(self.ssq / self.n) if self.n else None,
                "max_abs_mV": self.scale if self.n else None}


def _excluded_runs(mask, start, stop):
    """Native sample indices [i,j), not physical-time exclusion endpoints."""
    runs = []
    i = start
    while i < stop:
        if mask[i]:
            i += 1
            continue
        j = i + 1
        while j < stop and not mask[j]:
            j += 1
        runs.append((i, j))
        if len(runs) > MAX_RUNS:
            raise ValueError("synthetic mask interval capacity exceeded")
        i = j
    return tuple(runs)


def _event_report(events, start, pulse):
    out = {"presence": bool(events), "count": len(events),
           "first_latency_ns": events[0] - start if events else None}
    if pulse:
        bins = [0] * 8
        for t in events:
            bins[(t - start) // NS_PER_MS] += 1
        out["one_ms_counts"] = tuple(bins)
    return out


def diagnose(coarse, reference, legacy, *, coarse_step_us):
    """Compare two synthetic paths on the same complete native grid.

    The labels 20/5 and 10/5 microseconds describe a caller-declared numerical
    profile, not verification that a solver, trial or refinement was performed.
    """
    if _int(coarse_step_us, "coarse step") not in (10, 20):
        raise ValueError("expected 20/5 or 10/5 microsecond profile")
    cb, rb = _trace(coarse), _trace(reference)
    g = coarse.grid
    if g != reference.grid:
        raise ValueError("mismatched fixture or native grids")
    if type(legacy) is not LegacyMasks:
        raise ValueError("expected all three original retained masks")
    aa, bb, ab = legacy.coarse_self, legacy.reference_self, legacy.joint
    for mask in (aa, bb, ab):
        if type(mask) is not tuple or len(mask) != g.sample_count or any(type(x) is not bool for x in mask):
            raise ValueError("invalid retained mask")
    if any(u != (a and b) for a, b, u in zip(aa, bb, ab, strict=True)):
        raise ValueError("joint retained mask is not intersection of self supports")

    ce, re = coarse.events_ns, reference.events_ns
    discord, timing = _discord(ce, re, g.end_ns)
    timing_limit = 500_000 if coarse_step_us == 20 else 100_000
    rmse_limit = 0.1 if coarse_step_us == 20 else 0.05
    edges = g.edges_ns
    full_grid = _Errors()
    windows = []
    for i, name in enumerate(PARTS):
        left, right = edges[i:i + 2]
        start = left // g.step_ns
        stop = right // g.step_ns + int(i == len(PARTS) - 1 and g.include_terminal)
        n = stop - start
        row = {"part": name, "interval_ns": (left, right), "native_range": (start, stop),
               "native_n": n, "coarse": _event_report(cb[i], left, name.startswith("pulse")),
               "reference": _event_report(rb[i], left, name.startswith("pulse"))}
        windows.append(row)
        if left == right:
            row["support"] = "structural_zero_length"
            continue
        errors = {key: _Errors() for key in ("full", "AA", "BB", "AB", "ref_only", "ref_and_owner")}
        discord_samples = 0
        for j in range(start, stop):
            r = _real(reference.voltage_mV[j])
            e = _real(coarse.voltage_mV[j]) - r
            if not isfinite(e):
                raise ValueError("unrepresentable voltage error")
            t = j * g.step_ns
            owner_equal = bisect_right(ce, t) == bisect_right(re, t)
            discord_samples += not owner_equal
            full_grid.add(e)
            for key, keep in (("full", True), ("AA", aa[j]), ("BB", bb[j]), ("AB", ab[j]),
                              ("ref_only", r <= -40.0), ("ref_and_owner", r <= -40.0 and owner_equal)):
                if keep:
                    errors[key].add(e)
        stats = {key: v.report(n) for key, v in errors.items()}
        low = tuple(k for k in ("AA", "BB") if 2 * stats[k]["n"] < n)
        if low:
            loss = "self_insufficient"
        elif 2 * stats["AB"]["n"] < n:
            loss = "cross_only"
        else:
            loss = "sufficient_legacy_coverage"
        chosen = stats["ref_and_owner"]
        enough = chosen["n"] >= 20 and 2 * chosen["n"] >= n
        row.update(support="measured", errors=stats, legacy_coverage=loss, insufficient_self=low,
                   excluded_native_runs={k: _excluded_runs(m, start, stop)
                                         for k, m in (("AA", aa), ("BB", bb), ("AB", ab))},
                   owner_discord_samples=discord_samples,
                   supplemental_support="scorable" if enough else "insufficient",
                   rmse_within_proposed_tolerance=chosen["rmse_mV"] <= rmse_limit if enough else None)
    same_count = len(ce) == len(re)
    same_ownership = same_count and all(len(a) == len(b) for a, b in zip(cb, rb, strict=True))
    return {"scope": "synthetic_numerical_diagnostic_only", "profile_us": (coarse_step_us, 5),
            "grid_n": g.sample_count, "full_grid": full_grid.report(g.sample_count),
            "coarse_events": len(ce), "reference_events": len(re), "equal_count": same_count,
            "equal_ordered_partition_ownership": same_ownership, "max_rank_error_ns": max(timing) if timing else None,
            "rank_timing_limit_ns": timing_limit, "rmse_limit_mV": rmse_limit,
            "timing_within_proposed_tolerance": max(timing) <= timing_limit if timing else None,
            "owner_discord_intervals_ns": discord,
            "max_owner_discord_ns": max((b - a for a, b in discord), default=0),
            "terminal_owner_discord": g.include_terminal and not same_count, "windows": tuple(windows)}
