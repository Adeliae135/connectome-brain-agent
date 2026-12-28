"""Opt-in CPU mixed-precision fixture, NOT a calibrated biological model.

Units: conductance=nS, time=ms, potential=mV, model current=pA.
An event's nonnegative magnitude is an isolated continuous-time peak
marker, not an instantaneous conductance increment. This module is not
imported by or dispatched from any live circuit/runtime. State and coefficients
are explicitly float64; samples use the declared float32 or float64 output.
"""
from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
import math
from numbers import Real

import numpy as np


def _finite_real(value, name: str) -> float:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, Real):
        raise TypeError(f"{name} must be a real scalar")
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"{name} must be finite")
    return result


def _positive(value, name: str) -> float:
    result = _finite_real(value, name)
    if result <= 0:
        raise ValueError(f"{name} must be positive")
    return result


@dataclass(frozen=True)
class SyntheticChannel:
    rise_ms: float
    decay_ms: float
    reversal_mV: float

    def __post_init__(self):
        rise = _positive(self.rise_ms, "rise_ms")
        decay = _positive(self.decay_ms, "decay_ms")
        reversal = _finite_real(self.reversal_mV, "reversal_mV")
        # This deliberately bounded fixture refuses near-degenerate models,
        # rather than changing them or silently adopting the limiting kernel.
        ratio = decay / rise
        if not math.isfinite(ratio) or ratio < 1.01:
            raise ValueError("decay_ms / rise_ms must be finite and >= 1.01")
        object.__setattr__(self, "rise_ms", rise)
        object.__setattr__(self, "decay_ms", decay)
        object.__setattr__(self, "reversal_mV", reversal)


@dataclass(frozen=True)
class _Coefficients:
    fast: float
    slow: float
    difference: float
    normalization: float
    peak_ms: float


def _coefficients(channel: SyntheticChannel, dt_ms: float) -> _Coefficients:
    rise, decay = channel.rise_ms, channel.decay_ms
    gap = decay - rise
    delta = (gap / decay) / rise
    peak = rise * (decay / gap) * math.log1p(gap / rise)
    slow = math.exp(-dt_ms / decay)
    fast = math.exp(-dt_ms / rise)
    difference = slow * (-math.expm1(-dt_ms * delta))
    denominator = math.exp(-peak / decay) * (-math.expm1(-peak * delta))
    if not math.isfinite(denominator) or denominator <= 0:
        raise ValueError("peak normalization is not representable")
    normalization = 1.0 / denominator
    if not all(math.isfinite(v) and v > 0 for v in
               (fast, slow, difference, normalization, peak)):
        raise ValueError("coefficients are not representable")
    return _Coefficients(fast, slow, difference, normalization, peak)


def arrival_tick(source_tick: int, delay_ms: float, dt_ms: float) -> int:
    """Declare a positive grid-aligned delay; never round or update live adapters."""
    if type(source_tick) is not int or source_tick < 0:
        raise ValueError("source_tick must be a nonnegative integer")
    _positive(delay_ms, "delay_ms")
    _positive(dt_ms, "dt_ms")
    ratio = Fraction(str(delay_ms)) / Fraction(str(dt_ms))
    if ratio.denominator != 1 or ratio.numerator <= 0:
        raise ValueError("delay must be a positive integer multiple of dt_ms")
    return source_tick + ratio.numerator


@dataclass(frozen=True)
class MixedPrecisionSample:
    tick: int
    conductance_nS: np.ndarray
    current_pA: np.ndarray


@dataclass(frozen=True)
class MixedPrecisionCheckpoint:
    contract: tuple
    tick: int
    fast_trace_nS: np.ndarray
    conductance_nS: np.ndarray


class MixedPrecisionBiexponentialFixture:
    """Independent-channel, fixed-grid, causal mixed-precision recurrence.

    Each step returns the sample at the current grid tick *after* adding
    arrivals. The first call samples t=0. Subsequent calls propagate the
    previous state forward by dt, then add arrivals to the fast trace only.
    Current is sampled using the supplied voltage, never integrated here.
    """

    def __init__(self, channels: tuple[SyntheticChannel, ...], *,
                 dt_ms: float, output_dtype):
        if type(channels) is not tuple or not channels or not all(
                isinstance(c, SyntheticChannel) for c in channels):
            raise ValueError("channels must be a nonempty tuple of SyntheticChannel")
        self._channels = channels
        self._dt_ms = _positive(dt_ms, "dt_ms")
        self._output_dtype = np.dtype(output_dtype)
        self._state_dtype = np.dtype(np.float64)
        if self._output_dtype not in (np.dtype(np.float32), np.dtype(np.float64)):
            raise TypeError("output_dtype must be float32 or float64")
        self._shape = (len(channels),)
        self._max_output = float(np.finfo(self._output_dtype).max)
        coefficients = tuple(_coefficients(c, self._dt_ms) for c in channels)
        # Validate the old arithmetic dtype's admissibility envelope before
        # retaining the explicit higher-precision state/coefficients. This
        # does not silently broaden v1's permitted coefficient domain.
        values = ([c.fast for c in coefficients], [c.slow for c in coefficients],
                  [c.difference for c in coefficients],
                  [c.normalization for c in coefficients],
                  [c.reversal_mV for c in channels])
        with np.errstate(over="ignore", invalid="ignore", under="ignore"):
            envelope = tuple(np.array(v, dtype=self._output_dtype) for v in values)
        fast, slow, difference, normalization, reversal = envelope
        if (not all(np.all(np.isfinite(a)) for a in envelope)
                or not np.all((0 < fast) & (fast < 1))
                or not np.all((0 < slow) & (slow < 1))
                or not np.all(difference > 0)
                or not np.all(normalization > 0)):
            raise ValueError("coefficients fail the conserved output-dtype envelope")
        (self._fast, self._slow, self._difference,
         self._normalization, self._reversal_mV) = (
            np.array(v, dtype=self._state_dtype) for v in values)
        self._contract = ("mixed_state_float64_v2",
                          tuple((c.rise_ms, c.decay_ms, c.reversal_mV)
                                for c in channels), self._dt_ms,
                          self._output_dtype.name, self._state_dtype.name)
        self._r = np.zeros(self._shape, dtype=self._state_dtype)
        self._g = np.zeros(self._shape, dtype=self._state_dtype)
        self._tick = -1

    @property
    def output_dtype(self) -> np.dtype:
        return self._output_dtype

    @property
    def state_dtype(self) -> np.dtype:
        return self._state_dtype

    def _array(self, x, name: str, *, dtype: np.dtype,
               nonnegative: bool) -> np.ndarray:
        if not isinstance(x, np.ndarray) or x.dtype != dtype:
            raise TypeError(f"{name} must be an ndarray of the declared dtype")
        if x.shape != self._shape:
            raise ValueError(f"{name} must have the declared channel shape")
        if (not np.all(np.isfinite(x)) or (nonnegative and np.any(x < 0))
                or np.any(np.abs(x) > self._max_output)):
            raise ValueError(f"{name} must be finite, in the conserved output range"
                             " and, if required, nonnegative")
        return x

    def step(self, arrivals_peak_nS: np.ndarray,
             membrane_mV: np.ndarray) -> MixedPrecisionSample:
        arrivals = self._array(arrivals_peak_nS, "arrivals_peak_nS",
                               dtype=self._output_dtype, nonnegative=True).astype(self._state_dtype)
        voltage = self._array(membrane_mV, "membrane_mV",
                              dtype=self._output_dtype, nonnegative=False).astype(self._state_dtype)
        # Compute local candidates first; invalid or overflowing inputs must
        # not partially advance the fixture.
        with np.errstate(over="ignore", invalid="ignore", under="ignore"):
            if self._tick < 0:
                next_r = self._r.copy()
                next_g = self._g.copy()
            else:
                next_g = self._slow * self._g + self._difference * self._r
                next_r = self._fast * self._r
            next_r = next_r + self._normalization * arrivals
            current = next_g * (self._reversal_mV - voltage)
        if (not all(np.all(np.isfinite(a)) for a in (next_r, next_g, current))
                or np.any(next_r < 0) or np.any(next_g < 0)
                or any(np.any(np.abs(a) > self._max_output)
                       for a in (next_r, next_g, current))):
            raise ValueError("step produced state/current outside the conserved output range")
        with np.errstate(over="ignore", invalid="ignore", under="ignore"):
            sampled_g = next_g.astype(self._output_dtype)
            sampled_current = current.astype(self._output_dtype)
        if not all(np.all(np.isfinite(a)) for a in (sampled_g, sampled_current)):
            raise ValueError("sampled output is not representable")
        self._r, self._g = next_r, next_g
        self._tick += 1
        return MixedPrecisionSample(self._tick, sampled_g, sampled_current)

    def checkpoint(self) -> MixedPrecisionCheckpoint:
        return MixedPrecisionCheckpoint(self._contract, self._tick,
                                   self._r.copy(), self._g.copy())

    def restore(self, checkpoint: MixedPrecisionCheckpoint) -> None:
        if not isinstance(checkpoint, MixedPrecisionCheckpoint):
            raise TypeError("checkpoint must be a MixedPrecisionCheckpoint")
        if checkpoint.contract != self._contract:
            raise ValueError("checkpoint contract differs")
        if type(checkpoint.tick) is not int or checkpoint.tick < -1:
            raise ValueError("checkpoint tick is invalid")
        r = self._array(checkpoint.fast_trace_nS, "fast_trace_nS",
                        dtype=self._state_dtype, nonnegative=True)
        g = self._array(checkpoint.conductance_nS, "conductance_nS",
                        dtype=self._state_dtype, nonnegative=True)
        if checkpoint.tick == -1 and (np.any(r != 0) or np.any(g != 0)):
            raise ValueError("pre-start state must be zero")
        self._r, self._g, self._tick = r.copy(), g.copy(), checkpoint.tick
