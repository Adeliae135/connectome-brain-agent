"""Disabled ordinary-AdEx continuous equilibrium marker, manufactured only."""
from dataclasses import dataclass, replace
from fractions import Fraction
from math import isfinite, log1p

ORDINARY_SOURCE_GIT = "bb6b15afc97e8516ae1d06f8b1acd501cce7a962"
CONDITIONAL_SOURCE_GIT = "2781f33ee257f481c2528375dadede8ea42df4a0"
RELEASE_ENABLED = False
# Prospective mathematical fixture domain, not a biological or solver gate.
KINK_GAP_Z = Fraction(1, 2**40)
MAX_RETURNED_Z_DISPLACEMENT = Fraction(1, 2**40)


class MarkerError(ValueError):
    pass


def _require(ok, reason):
    if not ok:
        raise MarkerError(reason)


def _fraction(x):
    _require(type(x) in (int, float), "marker_invalid_scalar")
    try:
        v = float(x)
    except (ValueError, OverflowError) as exc:
        raise MarkerError("marker_invalid_scalar") from exc
    _require(isfinite(v) and (type(x) is not int or int(v) == x),
             "marker_invalid_scalar")
    return Fraction.from_float(v)


def _binary64(x, reason):
    try:
        v = float(x)
    except (ValueError, OverflowError) as exc:
        raise MarkerError(reason) from exc
    _require(isfinite(v) and (x == 0 or v != 0.), reason)
    return v


@dataclass(frozen=True)
class Parameters:
    capacitance_pF: float
    leak_nS: float
    resting_mV: float
    threshold_mV: float
    delta_mV: float
    adaptation_nS: float
    tau_ms: float
    cutoff_mV: float


@dataclass(frozen=True)
class Marker:
    kind: str
    slope_nS: float
    exponent: float
    voltage_mV: float
    current_pA: float
    trace_per_ms: float
    determinant_per_ms2: float


@dataclass(frozen=True)
class Inverse:
    threshold_mV: float
    achieved: Marker
    returned_current_minus_target_pA: float


def _terms(p):
    _require(type(p) is Parameters, "marker_invalid_parameters")
    C, g, el, vt, delta, a, tau, cutoff = tuple(
        _fraction(getattr(p, k)) for k in Parameters.__dataclass_fields__)
    _require(C > 0 and g > 0 and delta > 0 and a >= 0 and tau > 0,
             "marker_invalid_parameters")
    # Compare a*tau versus C exactly for binary64 input values.
    if a*tau < C:
        kind, slope = "determinant_zero_first", a
    elif a*tau > C:
        kind, slope = "trace_zero_first", C/tau
    else:
        kind, slope = "double_zero", a
    ratio = _binary64(slope/g, "marker_unrepresentable_ratio")
    z = _fraction(log1p(ratio))
    _require(slope == 0 or z > 0, "marker_unrepresentable_exponent")
    # The stable low branch is before the upper clipping kink.
    _require(z < 20-KINK_GAP_Z, "marker_at_or_after_upper_clip")
    return C, g, el, vt, delta, a, tau, cutoff, kind, slope, z


def _marker(p):
    C, g, el, vt, delta, a, tau, cutoff, kind, slope, z = _terms(p)
    # No reset/cutoff dynamics are inferred: the continuous marker must
    # exist strictly below the event cutoff, away from its boundary.
    cutoff_z = (cutoff-vt)/delta
    _require(z < cutoff_z-KINK_GAP_Z, "marker_at_or_after_cutoff")
    vf = vt+delta*z
    v = _binary64(vf, "marker_unrepresentable_voltage")
    vr = _fraction(v)
    _require(vr < cutoff, "marker_rounded_to_cutoff")
    # Form the exponent of the returned binary64 voltage exactly from
    # the input binary64 VT and Delta, not via a rounded V-VT float.
    zr = (vr-vt)/delta
    _require(-50+KINK_GAP_Z < zr < 20-KINK_GAP_Z,
             "marker_returned_exponent_at_or_after_clip")
    _require(zr < cutoff_z-KINK_GAP_Z, "marker_rounded_near_cutoff")
    _require(abs(zr-z) <= MAX_RETURNED_Z_DISPLACEMENT,
             "marker_returned_exponent_displacement")
    G = g+a
    I = G*(vf-el)-delta*(g+slope)
    tr = slope/C-1/tau
    det = (a-slope)/(C*tau)
    _require(
        (kind == "determinant_zero_first" and tr < 0 and det == 0)
        or (kind == "trace_zero_first" and tr == 0 and det > 0)
        or (kind == "double_zero" and tr == 0 and det == 0),
        "marker_linear_classification_inconsistent")
    return Marker(kind, _binary64(slope, "marker_unrepresentable_slope"),
                  float(z), v, _binary64(I, "marker_unrepresentable_current"),
                  _binary64(tr, "marker_unrepresentable_trace"),
                  _binary64(det, "marker_unrepresentable_determinant"))


def _threshold_for_marker(p, target_pA):
    C, g, el, _, delta, a, tau, cutoff, kind, slope, z = _terms(p)
    target = _fraction(target_pA)
    # Exact linear inversion conditional on fixed C,g,EL,Delta,a,tau.
    vt_f = el+(target+delta*(g+slope))/(g+a)-delta*z
    vt = _binary64(vt_f, "marker_unrepresentable_threshold")
    # The rounded threshold must itself have an admissible marker.
    result = _marker(replace(p, threshold_mV=vt))
    difference = _fraction(result.current_pA)-target
    return Inverse(vt, result,
                   _binary64(difference, "marker_unrepresentable_residual"))


def execute_actual(*args, **kwargs):
    raise MarkerError("ordinary_equilibrium_marker_not_admitted")
