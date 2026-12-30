"""Generated post-event recovery toy; no recording reader or physiological gate.

Run a finite, predeclared synthetic suite. The target is an observable decay
proxy, not voltage, a solver, membrane dynamics, or a model of spike generation.
"""
from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations
from math import exp, fsum, sqrt
from random import Random

TAUS = (8, 12, 20, 32, 50, 80, 120, 200, 320)
SEEDS = (19, 73, 211, 997)
REPEATS = 4
MIN_SHARE = .1
MIN_RATIO = 3.
MAX_COSINE = .98
MIN_RELATIVE_MSE_GAIN = .20
PROFILE_FLOOR = 1e-12
EVAL_SEED_OFFSET = 1_000_000


@dataclass(frozen=True)
class Protocol:
    events_ms: tuple[int, ...]
    probe_ages_ms: tuple[int, ...]

    @property
    def probes(self):
        return tuple(self.events_ms[-1] + age for age in self.probe_ages_ms)


def _protocols(trains, ages):
    return tuple(Protocol(train, ages) for train in trains)


RICH_TRAIN = _protocols(((0,), (0, 12, 24), (0, 40, 80)), (2, 8, 20, 60, 180))
RICH_EVAL = _protocols(((0,), (0, 18, 36), (0, 64, 128)), (4, 12, 35, 95, 250))
NARROW_TRAIN = tuple(Protocol((0,), tuple(range(age, age + 5))) for age in (1, 2, 3))
NARROW_EVAL = tuple(Protocol((0,), tuple(range(age, age + 5))) for age in (8, 9, 10))

TWO = ((12, 30.), (120, 18.))
ONE = ((50, 48.),)
EQUAL = ((50, 30.), (50, 18.))
NEAR = ((50, 30.), (80, 18.))
NULL = ()
# Case descriptors are fixed before any run; preserve all outcomes.
CASES = (
    ("rich_two_exact", "rich", TWO, 0.),
    ("rich_two_low", "rich", TWO, .5),
    ("rich_two_stress", "rich", TWO, 8.),
    ("rich_one_exact", "rich", ONE, 0.),
    ("rich_one_low", "rich", ONE, .5),
    ("rich_equal_exact", "rich", EQUAL, 0.),
    ("rich_near_exact", "rich", NEAR, 0.),
    ("rich_null_low", "rich", NULL, .5),
    ("narrow_two_exact", "narrow", TWO, 0.),
    ("narrow_two_low", "narrow", TWO, .5),
)


def _generate(protocols, truth, sigma, seed):
    """Generate exact state recurrence, then independent toy readout noise."""
    rng = Random(seed)
    rows = []
    for protocol in protocols:
        values = []
        for tick in protocol.probes:
            # Generator deliberately uses event-by-event state propagation,
            # not the fitter's direct impulse-response column.
            states = [0.] * len(truth)
            previous = 0
            for event in protocol.events_ms:
                if event > tick:
                    break
                for i, (tau, jump) in enumerate(truth):
                    states[i] = states[i] * exp(-(event - previous) / tau) + jump
                previous = event
            exact = fsum(st * exp(-(tick - previous) / tau)
                         for st, (tau, _) in zip(states, truth, strict=True))
            noisy = fsum(exact + rng.gauss(0., sigma) for _ in range(REPEATS)) / REPEATS
            values.append(noisy)
        rows.append(tuple(values))
    return tuple(rows)


def _flat(rows):
    return tuple(x for row in rows for x in row)


def _dot(a, b):
    return fsum(x * y for x, y in zip(a, b, strict=True))


def _mse(prediction, observed):
    return fsum((p - y) ** 2 for p, y in zip(prediction, observed, strict=True)) / len(observed)


def _column(protocols, tau):
    return tuple(fsum(exp(-(tick - event) / tau) for event in p.events_ms if event <= tick)
                 for p in protocols for tick in p.probes)


@dataclass(frozen=True)
class _Fit:
    taus: tuple[int, ...]
    gains: tuple[float, ...]
    loss: float
    cosine: float | None
    norm_shares: tuple[float, ...]


def _candidate(taus, gains, columns, observed, cosine):
    prediction = tuple(fsum(g * v for g, v in zip(gains, vs, strict=True))
                       for vs in zip(*columns, strict=True))
    shares = tuple(g * sqrt(_dot(col, col)) for g, col in zip(gains, columns, strict=True))
    norm_sum = fsum(shares)
    shares = tuple(s / norm_sum for s in shares) if norm_sum else tuple(0. for _ in shares)
    return _Fit(taus, gains, _mse(prediction, observed), cosine, shares)


def _single(tau, col, y):
    g = max(0., _dot(col, y) / _dot(col, col))
    return _candidate((tau,), (g,), (col,), y, None)


def _double(taus, x, z, y):
    xx, zz, xz = _dot(x, x), _dot(z, z), _dot(x, z)
    xy, zy = _dot(x, y), _dot(z, y)
    rho = xz / sqrt(xx * zz)
    # Nonnegative 2-variable least squares: both axis minima and origin,
    # plus the interior normal-equation solution if feasible.
    options = [(0., 0.), (max(0., xy / xx), 0.), (0., max(0., zy / zz))]
    det = xx * zz - xz * xz
    if det > 0.:
        a, b = (xy * zz - zy * xz) / det, (zy * xx - xy * xz) / det
        if a >= 0. and b >= 0.:
            options.append((a, b))
    return min((_candidate(taus, ab, (x, z), y, rho) for ab in options),
               key=lambda f: (f.loss, f.gains))


def _train(protocols, rows, sigma):
    # Each protocol has the same number of probes and repetitions.
    # The corpus and its exact equal-protocol weights are fixed.
    y = _flat(rows)
    cols = {tau: _column(protocols, tau) for tau in TAUS}
    singles = tuple(_single(tau, cols[tau], y) for tau in TAUS)
    doubles = tuple(_double((a, b), cols[a], cols[b], y)
                    for a, b in combinations(TAUS, 2))
    one = min(singles, key=lambda f: (f.loss, f.taus, f.gains))
    two = min(doubles, key=lambda f: (f.loss, f.taus, f.gains))
    tolerance = max(PROFILE_FLOOR, sigma ** 2 / REPEATS)
    profile = tuple(f for f in doubles if f.loss <= two.loss + tolerance)
    # Check the entire fixed grid profile rather than merely the winning fit.
    checks = {
        "noncollapsed": all(min(f.gains) > 0. for f in profile),
        "separated": all(f.taus[1] / f.taus[0] >= MIN_RATIO for f in profile),
        "conditioned": all(f.cosine <= MAX_COSINE for f in profile),
        "contribution": all(min(f.norm_shares) >= MIN_SHARE for f in profile),
        "unique_pair": len(profile) == 1,
    }
    return one, two, profile, checks, tolerance, len(singles), len(doubles)


def _prediction(protocols, fit):
    columns = tuple(_column(protocols, tau) for tau in fit.taus)
    return tuple(fsum(g * v for g, v in zip(fit.gains, vs, strict=True))
                 for vs in zip(*columns, strict=True))


def _receipt(fit):
    return {"time_constants_ms": fit.taus, "gains_pA": fit.gains,
            "train_rmse_pA": sqrt(fit.loss), "gram_cosine": fit.cosine,
            "contribution_norm_shares": fit.norm_shares}


def run_case(case_name, seed):
    """Only predeclared generated fixtures; there is no external trace input."""
    if type(case_name) is not str or type(seed) is not int or seed not in SEEDS:
        raise ValueError("expected predeclared synthetic case and seed")
    matches = tuple(row for row in CASES if row[0] == case_name)
    if len(matches) != 1:
        raise ValueError("unknown synthetic case")
    _, design, truth, sigma = matches[0]
    tr, ev = (RICH_TRAIN, RICH_EVAL) if design == "rich" else (NARROW_TRAIN, NARROW_EVAL)
    train = _generate(tr, truth, sigma, seed)
    one, two, profile, checks, tolerance, n_one, n_two = _train(tr, train, sigma)
    # Freeze both training fits, grid profile, checks and evaluation predictions
    # before generating the independent evaluation observations.
    p_one, p_two = _prediction(ev, one), _prediction(ev, two)
    test = _flat(_generate(ev, truth, sigma, seed + EVAL_SEED_OFFSET))
    l1, l2 = _mse(p_one, test), _mse(p_two, test)
    improvement = l1 - l2
    relative = improvement / l1 if l1 > 0. else None
    predictive = (relative is not None and relative >= MIN_RELATIVE_MSE_GAIN
                  and improvement > tolerance)
    signature = all(checks.values()) and predictive
    return {
        "scope": "fabricated_observable_recovery_only",
        "case": case_name, "seed": seed, "design": design, "generated_truth": truth,
        "noise_sd_pA": sigma, "repeats_per_point": REPEATS,
        "train_protocol_count": len(tr), "eval_protocol_count": len(ev),
        "train_points": len(_flat(train)), "eval_points": len(test),
        "train_single_candidates": n_one, "train_pair_candidates": n_two,
        "one_timescale": _receipt(one), "two_timescale": _receipt(two),
        "near_optimal_grid_pairs_ms": tuple(f.taus for f in profile),
        "train_checks": checks, "profile_tolerance_pA2": tolerance,
        "eval_one_mse_pA2": l1, "eval_two_mse_pA2": l2,
        "eval_one_rmse_pA": sqrt(l1), "eval_two_rmse_pA": sqrt(l2),
        "eval_mse_reduction_pA2": improvement, "eval_relative_mse_reduction": relative,
        "independent_pattern_advantage": predictive,
        "signature": ("distinct_two_scale_signature_in_toy" if signature
                      else "no_supported_two_scale_signature_in_toy"),
    }


def run_suite():
    return tuple(run_case(case[0], seed) for case in CASES for seed in SEEDS)
