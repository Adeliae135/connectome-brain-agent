"""Conditional observed-trajectory AdEx residual/sensitivity diagnostic.

Evaluation only. No acquisition, simulation of voltage, optimization, parameter
selection, or biological validation. Observed V is held fixed in derivatives.
"""
from __future__ import annotations

from dataclasses import dataclass
from math import exp, expm1, fsum, isfinite, log
import numpy as np

PARAMETER_ORDER = ("kappa", "tau_h_ms", "a_nS", "tau_w_ms", "b_pA")
COMPONENT_UNITS = (
    "pA*ms", "pA*ms/kappa", "pA*ms/ms",
    "pA*ms/nS", "pA*ms/ms", "pA*ms/pA",
)
MAX_SEGMENTS = 16_384
MAX_WINDOWS = 256
CLIP_LOW, CLIP_HIGH = -50.0, 20.0
KINK_MARGIN = 1e-12
ROOT_WIDTH_FACTOR = 1e-12
ROOT_ITERATIONS = 80


class DiagnosticError(ValueError):
    """Input, differentiability, quadrature or identifiability contract failure."""


def _require(ok, reason):
    if not ok:
        raise DiagnosticError(reason)


def _finite(x):
    if type(x) not in (int, float):
        return False
    try:
        return isfinite(x)
    except (OverflowError, TypeError):
        return False


def _sum(values, reason):
    try:
        result = fsum(values)
    except (OverflowError, ValueError) as exc:
        raise DiagnosticError(reason) from exc
    _require(isfinite(result), reason)
    return result


@dataclass(frozen=True)
class KnownCell:
    capacitance_pF: float
    leak_nS: float
    resting_mV: float
    threshold_mV: float  # known VT + known trial offset
    delta_mV: float
    cutoff_mV: float
    reset_mV: float
    baseline_mV: float
    v0_mV: float
    h0_mV: float
    w0_pA: float


@dataclass(frozen=True)
class Parameters:
    kappa: float
    tau_h_ms: float
    a_nS: float
    tau_w_ms: float
    b_pA: float


@dataclass(frozen=True)
class Segment:
    t0_ms: float
    t1_ms: float
    v_start_mV: float
    v_end_pre_mV: float
    current_pA: float
    reset_post_mV: float | None = None  # right endpoint, never an interpolated jump


@dataclass(frozen=True)
class QuadratureTolerance:
    # Component-wise tolerances in COMPONENT_UNITS, fixed by the caller.
    atol: tuple = (1e-8,) * 6
    rtol: float = 1e-8


@dataclass(frozen=True)
class State:
    h_mV: float
    h_tau_mV_per_ms: float
    w_pA: float
    w_a_pA_per_nS: float
    w_tau_pA_per_ms: float
    w_b_pA_per_pA: float


@dataclass(frozen=True)
class Diagnostic:
    residual_pA_ms: tuple
    jacobian: tuple
    quadrature_abs_discrepancy: tuple  # per window, COMPONENT_UNITS
    terminal_state: State
    windows: tuple
    event_count: int
    clip_pieces_low: int
    clip_pieces_interior: int
    clip_pieces_high: int
    maximum_clip_root_bracket_ms: float
    segment_count: int


@dataclass(frozen=True)
class RankReport:
    singular_values: tuple
    numerical_rank: int
    numerical_rank_tolerance: float
    condition_number: float | None
    minimum_scaled_singular: float
    minimum_required_singular: float
    full_rank_at_declared_noise_scale: bool
    window_count: int


def _validate(cell, p, segments, windows, tolerance):
    _require(type(cell) is KnownCell and type(p) is Parameters,
             "invalid_known_cell_or_parameters")
    _require(all(_finite(v) for v in vars(cell).values()) and
             cell.capacitance_pF > 0 and cell.leak_nS > 0 and
             cell.delta_mV > 0 and cell.reset_mV < cell.cutoff_mV and
             cell.v0_mV < cell.cutoff_mV, "invalid_known_cell")
    _require(all(_finite(v) for v in vars(p).values()) and
             0 <= p.kappa <= .2 and p.tau_h_ms > 0 and p.a_nS >= 0 and
             p.tau_w_ms > 0 and p.b_pA >= 0, "invalid_parameters")
    _require(type(segments) is tuple and 1 <= len(segments) <= MAX_SEGMENTS,
             "invalid_or_unbounded_segments")
    t, v = 0., cell.v0_mV
    for s in segments:
        _require(type(s) is Segment and
                 all(_finite(x) for x in (s.t0_ms, s.t1_ms, s.v_start_mV,
                                         s.v_end_pre_mV, s.current_pA)),
                 "invalid_segment")
        _require(s.t0_ms == t and s.t1_ms > s.t0_ms and s.v_start_mV == v
                 and s.v_start_mV < cell.cutoff_mV
                 and abs(s.current_pA) <= 10_000.,
                 "noncontiguous_or_invalid_observation")
        _require(isfinite(s.t1_ms-s.t0_ms), "unbounded_duration")
        if s.reset_post_mV is None:
            _require(s.v_end_pre_mV < cell.cutoff_mV, "missing_explicit_reset")
            v = s.v_end_pre_mV
        else:
            _require(_finite(s.reset_post_mV)
                     and s.v_end_pre_mV == cell.cutoff_mV
                     and s.reset_post_mV == cell.reset_mV,
                     "ambiguous_or_model_incompatible_reset")
            v = s.reset_post_mV
        t = s.t1_ms
    _require(type(windows) is tuple and 1 <= len(windows) <= MAX_WINDOWS,
             "invalid_or_unbounded_windows")
    end = 0
    for window in windows:
        _require(type(window) is tuple and len(window) == 2
                 and all(type(k) is int for k in window)
                 and window[0] == end < window[1] <= len(segments),
                 "windows_must_partition_segments")
        end = window[1]
    _require(end == len(segments), "windows_must_cover_observation")
    _require(type(tolerance) is QuadratureTolerance
             and type(tolerance.atol) is tuple and len(tolerance.atol) == 6
             and all(_finite(v) and v > 0 for v in tolerance.atol)
             and _finite(tolerance.rtol) and tolerance.rtol >= 0,
             "invalid_quadrature_tolerance")


def _basis(t, tau):
    """Exact exponential filter basis and tau derivatives for a linear input."""
    u = t / tau
    _require(isfinite(u) and u >= 0, "unbounded_filter_duration")
    e = exp(-u)
    em1 = expm1(-u)
    f0 = -em1
    ep = (u * e) / tau
    if u < 1e-4:
        # Stable small-u Taylor evaluation of t-tau*(1-e) and its
        # derivative at fixed t, through u^6 (omitted terms O(u^7)).
        f1 = tau * u * u * (.5 + u*(-1/6 + u*(1/24 + u*(-1/120 + u/720))))
        f1p = u * u * (-.5 + u*(1/3 + u*(-1/8 + u*(1/30 - u/144))))
    else:
        f1 = t - tau*f0
        f1p = em1 + u*e
    result = e, f0, f1, ep, f1p
    _require(all(isfinite(x) for x in result), "nonfinite_filter_basis")
    return result


def _state_at(state, cell, p, v_start, slope, t):
    v_h = v_start-cell.baseline_mV
    v_w = v_start-cell.resting_mV
    e, f0, f1, ep, f1p = _basis(t, p.tau_h_ms)
    h = state.h_mV*e + v_h*f0 + slope*f1
    ht = state.h_tau_mV_per_ms*e + (state.h_mV-v_h)*ep + slope*f1p
    e, f0, f1, ep, f1p = _basis(t, p.tau_w_ms)
    filt = v_w*f0 + slope*f1
    w = state.w_pA*e + p.a_nS*filt
    wa = state.w_a_pA_per_nS*e + filt
    wt = (state.w_tau_pA_per_ms*e + (state.w_pA-p.a_nS*v_w)*ep
          + p.a_nS*slope*f1p)
    wb = state.w_b_pA_per_pA*e
    result = State(h, ht, w, wa, wt, wb)
    _require(all(isfinite(x) for x in vars(result).values()),
             "nonfinite_filter_state")
    return result


def _z_at(state, cell, p, v0, m, t):
    q = _state_at(state, cell, p, v0, m, t)
    z = (v0 + m*t - cell.threshold_mV - p.kappa*q.h_mV)/cell.delta_mV
    _require(isfinite(z), "nonfinite_exponent_argument")
    return z


def _clip_mode(z):
    if z < CLIP_LOW:
        return -1
    if z > CLIP_HIGH:
        return 1
    _require(CLIP_LOW < z < CLIP_HIGH, "nondifferentiable_clip_boundary")
    return 0


def _bisect(zfun, left, right, bound, length):
    fl = zfun(left)-bound
    fr = zfun(right)-bound
    _require((fl < 0 < fr) or (fr < 0 < fl), "unbracketed_clip_crossing")
    l, r = left, right
    width_limit = ROOT_WIDTH_FACTOR*max(1., length)
    for _ in range(ROOT_ITERATIONS):
        mid = l + (r-l)/2
        _require(l < mid < r, "unresolved_clip_crossing_precision")
        fm = zfun(mid)-bound
        if fm == 0.:
            return mid, 0.
        if (fm < 0) == (fl < 0):
            l, fl = mid, fm
        else:
            r, fr = mid, fm
        if r-l <= width_limit:
            root = l + (r-l)/2
            _require(left < root < right and l < root < r,
                     "unresolved_clip_crossing_precision")
            return root, r-l
    raise DiagnosticError("unresolved_clip_crossing_iterations")


def _pieces(state, cell, p, v0, m, length):
    """One analytic possible z-extremum, then monotone cap crossings."""
    zfun = lambda t: _z_at(state, cell, p, v0, m, t)
    a = v0-cell.baseline_mV-state.h_mV-p.tau_h_ms*m
    numerator = (1-p.kappa)*m*p.tau_h_ms
    denominator = p.kappa*a
    _require(all(isfinite(x) for x in (a, numerator, denominator)),
             "nonfinite_clip_extremum")
    knots = [0., length]
    if denominator != 0.:
        ratio = numerator/denominator
        _require(isfinite(ratio), "unbounded_clip_extremum")
        if 0. < ratio < 1.:
            t = -p.tau_h_ms*log(ratio)
            if 0. < t < length:
                knots.insert(1, t)
    zz = [zfun(t) for t in knots]
    # A positive-duration constant/near-constant interval at a cap can
    # have a one-sided parameter derivative. Do not report a rank for it.
    if max(zz)-min(zz) <= KINK_MARGIN:
        _require(all(abs(z-b) > KINK_MARGIN for z in zz
                     for b in (CLIP_LOW, CLIP_HIGH)),
                 "ambiguous_clip_boundary_plateau")
    points = set(knots)
    widest = 0.
    for l, r, zl, zr in zip(knots, knots[1:], zz, zz[1:]):
        for b in (CLIP_LOW, CLIP_HIGH):
            if min(zl, zr) < b < max(zl, zr):
                root, width = _bisect(zfun, l, r, b, length)
                _require(root not in points, "ambiguous_coincident_clip_roots")
                points.add(root)
                widest = max(widest, width)
    points = sorted(points)
    pieces = []
    for l, r in zip(points, points[1:]):
        mid = l + (r-l)/2
        _require(l < mid < r, "ambiguous_clip_piece")
        mode = _clip_mode(zfun(mid))
        pieces.append((l, r, mode))
    _require(1 <= len(pieces) <= 6, "invalid_clip_piece_count")
    return pieces, widest


def _integrand(state, cell, p, v0, m, t, mode):
    q = _state_at(state, cell, p, v0, m, t)
    z = (v0+m*t-cell.threshold_mV-p.kappa*q.h_mV)/cell.delta_mV
    _require(isfinite(z) and _clip_mode(z) == mode,
             "unresolved_clip_piece_classification")
    zclip = max(CLIP_LOW, min(CLIP_HIGH, z))
    e = exp(zclip)
    current = cell.leak_nS * cell.delta_mV * e
    slope = cell.leak_nS*e if mode == 0 else 0.
    # residual is observed integral minus model integral. E derivatives
    # enter with opposite sign; w derivatives enter with positive sign.
    r = (current-q.w_pA, slope*q.h_mV,
         slope*p.kappa*q.h_tau_mV_per_ms, q.w_a_pA_per_nS,
         q.w_tau_pA_per_ms, q.w_b_pA_per_pA)
    _require(all(isfinite(x) for x in r), "nonfinite_residual_integrand")
    return r


def _quadrature(state, cell, p, v0, m, piece, rule):
    l, r, mode = piece
    middle = l+(r-l)/2
    half = (r-l)/2
    xs, ws = rule
    values = [_integrand(state, cell, p, v0, m,
                         middle+half*float(x), mode) for x in xs]
    result = tuple(half*_sum((float(w)*v[k] for w, v in zip(ws, values)),
                             "nonfinite_quadrature_sum")
                   for k in range(6))
    _require(all(isfinite(x) for x in result), "nonfinite_quadrature")
    return result


def _after_event(state, p):
    return State(state.h_mV, state.h_tau_mV_per_ms,
                 state.w_pA+p.b_pA, state.w_a_pA_per_nS,
                 state.w_tau_pA_per_ms, state.w_b_pA_per_pA+1.)


def diagnose(cell, parameters, segments, windows, *, tolerance=QuadratureTolerance()):
    """Condition on complete supplied V/I segments; return residual and J.

    Residual is integral in pA*ms, J columns follow PARAMETER_ORDER.
    Reset discontinuities are explicit, with zero-duration V jump excluded
    from the capacitive integral; event time is not inferred or varied.
    A ValueError means the diagnostic abstains, never a partial rank report.
    """
    p = parameters
    _validate(cell, p, segments, windows, tolerance)
    coarse = np.polynomial.legendre.leggauss(8)
    fine = np.polynomial.legendre.leggauss(16)
    state = State(cell.h0_mV, 0., cell.w0_pA, 0., 0., 0.)
    residual, jacobian, discrepancy = [], [], []
    clips = {-1: 0, 0: 0, 1: 0}
    widest = 0.
    events = 0
    for start, stop in windows:
        obs_terms = []
        integrals = [[] for _ in range(6)]
        errors = [[] for _ in range(6)]
        for s in segments[start:stop]:
            length = s.t1_ms-s.t0_ms
            m = (s.v_end_pre_mV-s.v_start_mV)/length
            _require(isfinite(m), "nonfinite_observed_slope")
            pieces, width = _pieces(state, cell, p, s.v_start_mV, m, length)
            widest = max(widest, width)
            for piece in pieces:
                clips[piece[2]] += 1
                lo = _quadrature(state, cell, p, s.v_start_mV, m, piece, coarse)
                hi = _quadrature(state, cell, p, s.v_start_mV, m, piece, fine)
                for k in range(6):
                    integrals[k].append(hi[k])
                    errors[k].append(abs(hi[k]-lo[k]))
            # Exact integral of observed linear V and held I. Reset jump
            # is not part of either segment's capacitive continuous change.
            obs = (cell.capacitance_pF*(s.v_end_pre_mV-s.v_start_mV)
                   + length*(cell.leak_nS*((s.v_start_mV+s.v_end_pre_mV)/2
                                           - cell.resting_mV)-s.current_pA))
            _require(isfinite(obs), "nonfinite_observed_integral")
            obs_terms.append(obs)
            state = _state_at(state, cell, p, s.v_start_mV, m, length)
            if s.reset_post_mV is not None:
                events += 1
                state = _after_event(state, p)
                _require(all(isfinite(x) for x in vars(state).values()),
                         "nonfinite_post_event_state")
        values = tuple(_sum(x, "nonfinite_window_integral") for x in integrals)
        err = tuple(_sum(x, "nonfinite_quadrature_discrepancy") for x in errors)
        r = _sum(obs_terms, "nonfinite_observed_integral")-values[0]
        _require(isfinite(r) and all(isfinite(x) for x in values+err),
                 "nonfinite_window_result")
        limits = tuple(a+tolerance.rtol*abs(v)
                       for a, v in zip(tolerance.atol, values))
        _require(all(isfinite(x) for x in limits),
                 "nonfinite_quadrature_tolerance_limit")
        _require(all(e <= lim for e, lim in zip(err, limits)),
                 "quadrature_convergence_not_established")
        residual.append(r)
        jacobian.append(values[1:])
        discrepancy.append(err)
    return Diagnostic(tuple(residual), tuple(jacobian), tuple(discrepancy),
                      state, windows, events, clips[-1], clips[0], clips[1],
                      widest, len(segments))


def _numeric_array(value, reason):
    try:
        a = np.asarray(value)
        _require(a.dtype.kind in "fiu", reason)
        a = a.astype(np.float64, copy=False)
    except (TypeError, ValueError, OverflowError) as exc:
        raise DiagnosticError(reason) from exc
    _require(np.isfinite(a).all(), reason)
    return a


def rank_report(jacobian, parameter_scales, measurement_covariance,
                *, minimum_scaled_singular=1.):
    """Whiten J by explicit residual covariance; scale parameter units.

    Covariance is full covariance of the integrated residuals, in
    (pA*ms)^2, including correlations. No independence assumption.
    Practical rank compares local dimensionless singular values with a
    caller-declared engineering scale; this is not biological proof.
    """
    j = _numeric_array(jacobian, "invalid_jacobian")
    scales = _numeric_array(parameter_scales, "invalid_parameter_scales")
    covariance = _numeric_array(measurement_covariance,
                                "invalid_measurement_covariance")
    _require(j.ndim == 2 and 1 <= j.shape[0] <= MAX_WINDOWS
             and j.shape[1] == 5, "invalid_jacobian_shape")
    _require(scales.shape == (5,) and np.all(scales > 0),
             "invalid_parameter_scales")
    _require(covariance.shape == (len(j), len(j))
             and np.array_equal(covariance, covariance.T),
             "invalid_measurement_covariance_shape_or_symmetry")
    _require(_finite(minimum_scaled_singular) and minimum_scaled_singular > 0,
             "invalid_noise_scale_threshold")
    try:
        chol = np.linalg.cholesky(covariance)
        weighted = np.linalg.solve(chol, j) * scales[None, :]
        _require(np.isfinite(weighted).all(), "nonfinite_whitened_jacobian")
        singular = np.linalg.svd(weighted, compute_uv=False)
    except np.linalg.LinAlgError as exc:
        raise DiagnosticError("nonpositive_covariance_or_svd_failure") from exc
    _require(np.isfinite(singular).all(), "nonfinite_singular_values")
    s = np.pad(singular, (0, 5-len(singular)))
    tol = float(np.finfo(np.float64).eps*max(j.shape)*s[0])
    rank = int(np.count_nonzero(s > tol))
    condition = float(s[0]/s[-1]) if rank == 5 else None
    if condition is not None:
        _require(isfinite(condition), "nonfinite_condition_number")
    return RankReport(tuple(float(x) for x in s), rank, tol, condition,
                      float(s[-1]), float(minimum_scaled_singular),
                      bool(rank == 5 and s[-1] >= minimum_scaled_singular),
                      len(j))
