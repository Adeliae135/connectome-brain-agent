"""Evaluation-only, trial-constant excitability mixture for current-driven AdEx.

One latent threshold per *entire* current command. No raw-data reader,
heldout evaluator, per-observation state inference, main-runtime switch or RNG.
This is an Euler hypothesis, not a qualification of a biological protocol.
"""
from __future__ import annotations

from dataclasses import dataclass
from math import exp, fsum, isfinite, sqrt

# Existing empirical active parameter ordering, bounds and numerical convention:
# additional_active.py @ bb6b15afc97e8516ae1d06f8b1acd501cce7a962.
SCALES_MV = (0.0, 0.5, 1.0, 2.0)
MAX_STEPS = 1_500_000
WINDOW_CLOCK_MS = .02  # native Noise1 observation-index clock, not solver dt
MAX_WINDOWS = 3
MAX_REPEATS = 8
LOW = (-62., .5, -80., 0., 20., 0.)
HIGH = (-35., 4., -45., 5., 400., 120.)


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def finite(x):
    return type(x) in (float, int) and isfinite(x)


@dataclass(frozen=True)
class Cell:
    # c [pF], g [nS], el [mV], then vt, slope, reset, a, tau_w and b.
    passive: tuple
    active: tuple
    v0_mV: float
    w0_pA: float


@dataclass(frozen=True)
class Command:
    # Absolute current [pA], including holding; pass a frozen train-only
    # artifact, *not* unlabelled source arrays that might contain another seed.
    current_pA: tuple
    dt_ms: float
    # Native 0.02-ms sample indices, relative to the experiment start.
    # Existing Noise1 reference: an event has absolute time (k+1)*dt; score
    # it iff native_start*.02 <= event_ms < native_stop*.02.
    native_windows: tuple


@dataclass(frozen=True)
class Endpoint:
    count: int
    first_ms: float | None


def _validate(cell, cmd):
    require(type(cell) is Cell and type(cmd) is Command, "invalid_inputs")
    require(type(cell.passive) is tuple and len(cell.passive) == 3 and
            all(finite(x) for x in cell.passive) and cell.passive[0] > 0
            and cell.passive[1] > 0, "invalid_passive")
    require(type(cell.active) is tuple and len(cell.active) == len(LOW) and
            all(finite(x) and lo <= x <= hi for x, lo, hi in
                zip(cell.active, LOW, HIGH)), "invalid_active")
    require(finite(cell.v0_mV) and cell.v0_mV < -20. and finite(cell.w0_pA),
            "invalid_initial_state")
    require(type(cmd.current_pA) is tuple and 1 <= len(cmd.current_pA) <= MAX_STEPS
            and all(finite(i) and abs(i) <= 10_000. for i in cmd.current_pA),
            "invalid_or_unbounded_absolute_current")
    require(finite(cmd.dt_ms) and cmd.dt_ms in (.1, .02), "invalid_dt")
    native_count = len(cmd.current_pA) * (5 if cmd.dt_ms == .1 else 1)
    require(type(cmd.native_windows) is tuple and 1 <= len(cmd.native_windows) <= MAX_WINDOWS,
            "invalid_windows")
    end = 0
    for window in cmd.native_windows:
        require(type(window) is tuple and len(window) == 2 and
                all(type(i) is int for i in window) and
                end <= window[0] < window[1] <= native_count,
                "overlapping_or_invalid_bins")
        end = window[1]


def _trajectory(cell, cmd, offset, visit=None):
    c, g, el = cell.passive
    center, slope, reset, a, tau, b = cell.active
    vt = center + offset
    require(LOW[0] <= vt <= HIGH[0], "latent_member_outside_vt_bounds")
    v, w = cell.v0_mV, cell.w0_pA
    dt = cmd.dt_ms
    counts = [0] * len(cmd.native_windows)
    first = [None] * len(cmd.native_windows)
    bounds = tuple((start * WINDOW_CLOCK_MS, stop * WINDOW_CLOCK_MS)
                   for start, stop in cmd.native_windows)
    j = 0
    if visit is not None:
        visit(0, v, w, False)
    for k, cur in enumerate(cmd.current_pA):
        e = g * slope * exp(max(-50., min(20., (v - vt) / slope)))
        nxt = v + dt * (-g * (v - el) + e - w + cur) / c
        nxt_w = w + dt * (a * (v - el) - w) / tau
        require(isfinite(nxt) and isfinite(nxt_w), "nonfinite_numerical_state")
        spiked = nxt >= -20.
        if spiked:
            event_ms = (k + 1) * dt
            while j < len(bounds) and event_ms >= bounds[j][1]:
                j += 1
            if j < len(bounds) and bounds[j][0] <= event_ms:
                counts[j] += 1
                if first[j] is None:
                    first[j] = event_ms - bounds[j][0]
            v, w = reset, nxt_w + b
            require(isfinite(w), "nonfinite_post_spike_state")
        else:
            v, w = nxt, nxt_w
        if visit is not None:
            visit(k + 1, v, w, spiked)
    return tuple(Endpoint(n, t) for n, t in zip(counts, first))


def audit_member(cell, cmd, offset, visit):
    """Stream initial/post-step voltage, adaptation and spike flag for parity.

    The recorder receives no observed response. For large inputs the caller must
    perform bounded streaming comparisons, not collect all seven traces in RAM.
    """
    _validate(cell, cmd)
    require(finite(offset) and abs(offset) in SCALES_MV and callable(visit),
            "invalid_audit_member_or_visitor")
    return _trajectory(cell, cmd, offset, visit)


def forecast_bank(cell, cmd):
    """Seven whole-command trajectories: 0 or a symmetric two-point VT law.

    Offset mean 0, SD sigma. A branch persists across gaps and scored
    epochs, including all spikes in unscored gaps. No independently redrawn
    state per epoch or fitted latent label per observed trial.
    """
    _validate(cell, cmd)
    require(all(LOW[0] <= cell.active[0] + d <= HIGH[0]
                for d in (-SCALES_MV[-1], SCALES_MV[-1])),
            "incomplete_prespecified_scale_bank")
    bank = {0.: (_trajectory(cell, cmd, 0.),)}
    for s in SCALES_MV[1:]:
        bank[s] = (_trajectory(cell, cmd, -s), _trajectory(cell, cmd, s))
    return bank


def _features(trajectory, horizons):
    require(type(trajectory) is tuple and len(trajectory) == len(horizons),
            "incomplete_trajectory")
    values = []
    for ep, horizon in zip(trajectory, horizons):
        require(type(ep) is Endpoint and type(ep.count) is int and
                0 <= ep.count <= MAX_STEPS, "invalid_count")
        if ep.count == 0:
            require(ep.first_ms is None, "silent_not_censored")
            values.extend((0., 1., 0.))
        else:
            require(finite(ep.first_ms) and 0 <= ep.first_ms < horizon,
                    "invalid_first_time")
            # Keep presence separate from censoring, even after a time conversion.
            values.extend((1., ep.first_ms / horizon, ep.count / (1. + ep.count)))
    return tuple(values)


def energy_score(paths, observation, horizons):
    """Proper joint energy score on prespecified bounded endpoint features.

    Each path is one *joint* trajectory. Do not score independent combinations
    as if they were an observed trial; lower is better. Not a point gate.
    """
    require(type(horizons) is tuple and 1 <= len(horizons) <= MAX_WINDOWS and
            all(finite(h) and h > 0 for h in horizons), "invalid_horizons")
    require(type(paths) is tuple and 1 <= len(paths) <= MAX_REPEATS, "invalid_ensemble")
    vals = tuple(_features(v, horizons) for v in paths)
    target = _features(observation, horizons)
    def dist(a, b):
        return sqrt(fsum((x-y)**2 for x, y in zip(a, b)) / len(a))
    n = len(vals)
    return fsum(dist(v, target) for v in vals) / n - (
        fsum(dist(v, w) for i, v in enumerate(vals) for w in vals[:i]) / (n*n))


def fit_train(cell, cmd, observed_repeats, *, role):
    """One prespecified TRAIN command and cell, with paired leave-one-repeat-out.

    Return exploratory full-fit and descriptive TRAIN folds. The base dynamics
    and all seven paths are frozen independently of all observations. A fold
    selects sigma on its remaining repeats; the empirical control also
    excludes the scored repeat. This is not independent biological testing.
    Caller separately enforces source/split freeze and numerical guards.
    """
    require(role == "TRAIN", "not_training")
    require(type(observed_repeats) is tuple and 4 <= len(observed_repeats) <= MAX_REPEATS,
            "require_four_to_eight_complete_repeats")
    _validate(cell, cmd)
    horizons = tuple(e * WINDOW_CLOCK_MS - s * WINDOW_CLOCK_MS for s,e in cmd.native_windows)
    for obs in observed_repeats:
        _features(obs, horizons)
    bank = forecast_bank(cell, cmd)
    n = len(observed_repeats)
    table = {s: tuple(energy_score(paths, y, horizons) for y in observed_repeats)
             for s, paths in bank.items()}
    losses = {s: fsum(row) / n for s, row in table.items()}
    best = min(SCALES_MV, key=lambda s: (losses[s], s))
    folds = []
    for i, target in enumerate(observed_repeats):
        scale = min(SCALES_MV, key=lambda s:
                    (fsum(v for j, v in enumerate(table[s]) if j != i), s))
        empirical = observed_repeats[:i] + observed_repeats[i+1:]
        folds.append({"scale_mV": scale, "model": table[scale][i], "fixed": table[0.][i],
                      "empirical": energy_score(empirical, target, horizons)})
    return {"scale_mV": best, "mean_joint_scores": losses, "train_folds": tuple(folds)}
