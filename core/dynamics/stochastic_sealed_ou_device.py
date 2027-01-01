"""Tiny explicit-device supplied-noise OU pilot; no neuron or runtime wiring.

Consumes independently sealed host FP32 normal bytes. No Philox generation,
normal transformation, device libm, global RNG, CPU stepping or fallback.
The only device arithmetic is a bounded left-held FP32 OU recurrence and
an optional signed-zero-preserving supplied-drive composition.
"""
from dataclasses import dataclass
from hashlib import sha256
import json
import math
import os
import platform
import re
import struct
import sys

import torch

from core.dynamics.stochastic_normal_innovations import (
    InnovationError, SealedNormalTile, WordTileIdentity, TRANSFORM,
    verify_normal_tile,
)

MODEL = "sealed-supplied-ou-tiny-fp32-device-v1"
NORMAL_SOURCE_SHA256 = "1920b40438fb7fc8c8196271ac238e19301567c97fa357801b1ed40fd165c08e"
MAX_TICKS = 16
MAX_ORDINALS = 8
_MAX_U64 = (1 << 64) - 1
_F32 = struct.Struct("<f")
_LENGTH = struct.Struct(">Q")
_HEX = re.compile(r"[0-9a-f]{64}\Z")
_CUDA = re.compile(r"cuda:(0|[1-9][0-9]{0,2})\Z")


class DevicePilotError(ValueError):
    """This explicit tiny component cannot accept the request."""


def _need(condition, code):
    if not condition:
        raise DevicePilotError(code)


def _digest(value, code):
    _need(type(value) is str and _HEX.fullmatch(value) is not None, code)
    return value


def _seal(domain, meta, payload=b""):
    raw = json.dumps(meta, sort_keys=True, separators=(",", ":"),
                     ensure_ascii=True, allow_nan=False).encode("ascii")
    h = sha256(domain)
    for part in (raw, payload):
        h.update(_LENGTH.pack(len(part)))
        h.update(part)
    return h.hexdigest()


def _real(value, code):
    _need(type(value) in (int, float), code)
    try:
        v = float(value)
    except (ValueError, OverflowError) as exc:
        raise DevicePilotError(code) from exc
    _need(math.isfinite(v) and v > 0, code)
    return v


def _positive_hex(value):
    _need(type(value) is str, "coefficient_hex")
    try:
        v = float.fromhex(value)
    except (ValueError, OverflowError) as exc:
        raise DevicePilotError("coefficient_hex") from exc
    _need(math.isfinite(v) and v > 0 and v.hex() == value, "coefficient_hex")
    return v


@dataclass(frozen=True, slots=True)
class SealedOUCoefficients:
    dt_ms_hex: str
    tau_ms_hex: str
    stationary_std_pA_hex: str
    coefficient_bytes_le: bytes
    seal_sha256: str


def _coefficient_meta(c):
    return {"model": MODEL, "dt_ms_hex": c.dt_ms_hex,
            "tau_ms_hex": c.tau_ms_hex,
            "stationary_std_pA_hex": c.stationary_std_pA_hex,
            "encoding": "little-endian-f32-a-b"}


def make_ou_coefficients(*, dt_ms, tau_ms, stationary_std_pA):
    """Explicit engineering coefficients, computed once on host.

    This positive-noise pilot has no default parameters or disabled arm.
    """
    dt = _real(dt_ms, "dt_ms")
    tau = _real(tau_ms, "tau_ms")
    std = _real(stationary_std_pA, "stationary_std_pA")
    ratio = dt / tau
    _need(math.isfinite(ratio) and ratio > 0, "time_ratio")
    try:
        raw = (_F32.pack(math.exp(-ratio))
               + _F32.pack(std * math.sqrt(-math.expm1(-2.0 * ratio))))
    except (OverflowError, ValueError) as exc:
        raise DevicePilotError("coefficient_representation") from exc
    c = SealedOUCoefficients(dt.hex(), tau.hex(), std.hex(), raw, "0"*64)
    pin = _seal(b"sealed-ou-device-coefficients-v1\0", _coefficient_meta(c), raw)
    result = SealedOUCoefficients(dt.hex(), tau.hex(), std.hex(), raw, pin)
    _verify_coefficients(result, pin)
    return result


def _verify_coefficients(c, expected):
    _digest(expected, "expected_coefficient_seal")
    _need(type(c) is SealedOUCoefficients, "coefficient_type")
    _positive_hex(c.dt_ms_hex)
    _positive_hex(c.tau_ms_hex)
    _positive_hex(c.stationary_std_pA_hex)
    _need(type(c.coefficient_bytes_le) is bytes
          and len(c.coefficient_bytes_le) == 8, "coefficient_bytes")
    a, b = struct.unpack("<2f", c.coefficient_bytes_le)
    _need(math.isfinite(a) and 0 <= a < 1 and math.isfinite(b) and b > 0,
          "coefficient_representation")
    actual = _seal(b"sealed-ou-device-coefficients-v1\0",
                   _coefficient_meta(c), c.coefficient_bytes_le)
    _need(c.seal_sha256 == actual == expected, "coefficient_seal_mismatch")
    return c.coefficient_bytes_le


def _finite_f32_bytes(raw, count, code):
    _need(type(raw) is bytes and len(raw) == 4*count, code)
    _need(all(math.isfinite(x) for (x,) in _F32.iter_unpack(raw)), code)
    return raw


def _stream_pin(tile):
    i = tile.identity
    p = tile.provenance
    return _seal(b"sealed-ou-device-stream-v1\0", {
        "model": MODEL, "normal_source_sha256": NORMAL_SOURCE_SHA256,
        "transform": TRANSFORM, "key": list(i.key), "trial_id": i.trial_id,
        "draw_domain": i.draw_domain, "roster_sha256": i.roster_sha256,
        "logical_ordinals": list(i.logical_ordinals),
        "implementation_sha256": p.implementation_sha256,
        "libm_receipt_sha256": p.libm_receipt_sha256,
        "observed_context": list(p.observed_context),
    })


@dataclass(frozen=True, slots=True)
class PreparedSealedOUTile:
    identity: WordTileIdentity
    normal_sha256: str
    word_sha256: str
    stream_sha256: str
    coefficient_sha256: str
    coefficient_bytes_le: bytes
    draws_le: bytes
    drive_le: bytes | None
    drive_sha256: str | None


def prepare_sealed_ou_tile(
    tile: SealedNormalTile, *, expected_identity: WordTileIdentity,
    expected_word_sha256: str, expected_normal_sha256: str,
    coefficients: SealedOUCoefficients, expected_coefficient_sha256: str,
    drive_le: bytes | None = None, expected_drive_sha256: str | None = None,
) -> PreparedSealedOUTile:
    """Pure bounded admission of externally pinned bytes, no device access.

    No generation. Hashes bind bytes/identity but cannot establish scientific
    authority or authenticate an externally forged expected receipt.
    """
    _need(type(expected_identity) is WordTileIdentity
          and expected_identity.enabled is True, "enabled_identity_required")
    _need(type(expected_identity.steps) is int and 1 <= expected_identity.steps <= MAX_TICKS
          and type(expected_identity.logical_ordinals) is tuple
          and 1 <= len(expected_identity.logical_ordinals) <= MAX_ORDINALS,
          "tiny_tile_cap")
    _need(sys.byteorder == "little", "little_endian_host_required")
    try:
        draws = verify_normal_tile(tile, expected_identity=expected_identity,
                                  expected_word_sha256=expected_word_sha256,
                                  expected_normal_sha256=expected_normal_sha256)
    except InnovationError as exc:
        raise DevicePilotError("normal_tile_verification") from exc
    n = expected_identity.steps*len(expected_identity.logical_ordinals)
    _finite_f32_bytes(draws, n, "normal_shape_or_finite")
    coef = _verify_coefficients(coefficients, expected_coefficient_sha256)
    if drive_le is None:
        _need(expected_drive_sha256 is None, "absent_drive_pin")
    else:
        _digest(expected_drive_sha256, "expected_drive_sha256")
        _finite_f32_bytes(drive_le, n, "drive_shape_or_finite")
        _need(sha256(drive_le).hexdigest() == expected_drive_sha256, "drive_pin")
    return PreparedSealedOUTile(expected_identity, expected_normal_sha256,
                                expected_word_sha256, _stream_pin(tile),
                                expected_coefficient_sha256, coef, draws,
                                drive_le, expected_drive_sha256)


def _device_name(name):
    _need(type(name) is str and (name == "mps" or _CUDA.fullmatch(name) is not None),
          "explicit_accelerator_required")
    return name


def _select_device(name):
    name = _device_name(name)
    if name == "mps":
        _need(platform.system() == "Darwin" and platform.machine() in ("arm64", "aarch64"),
              "mps_arm64_required")
        _need(os.environ.get("PYTORCH_ENABLE_MPS_FALLBACK") == "0"
              and os.environ.get("PYTORCH_MPS_FAST_MATH") == "0", "mps_strict_environment")
        # Dedicated opted-in launcher must set those before importing torch.
        backend = getattr(torch.backends, "mps", None)
        _need(backend is not None and backend.is_built() and backend.is_available(),
              "mps_unavailable")
        return torch.device("mps")
    index = int(name.split(":", 1)[1])
    _need(torch.cuda.is_available() and index < torch.cuda.device_count(),
          "cuda_unavailable")
    return torch.device("cuda", index)


def _same_device(actual, target):
    if target.type == "mps":
        return actual.type == "mps" and actual.index in (None, 0)
    return target.type == "cuda" and actual.type == "cuda" and actual.index == target.index


def _tensor(t, shape, target, code):
    _need(type(t) is torch.Tensor and t.layout == torch.strided
          and t.dtype == torch.float32 and tuple(t.shape) == tuple(shape)
          and t.is_contiguous() and not t.requires_grad and _same_device(t.device, target),
          code)
    return t


def _f32_cpu_le(t):
    """Tiny integrity readback only, not a CPU arithmetic backend."""
    _need(type(t) is torch.Tensor and t.dtype == torch.float32
          and t.device.type == "cpu" and t.layout == torch.strided
          and t.is_contiguous() and 1 <= t.numel() <= MAX_TICKS*MAX_ORDINALS,
          "cpu_readback_tensor")
    values = t.detach().reshape(-1).tolist()
    _need(all(math.isfinite(x) for x in values), "nonfinite_readback")
    return b"".join(_F32.pack(x) for x in values)


def _cpu_from_le(raw, shape):
    count = math.prod(shape)
    _need(type(count) is int and 1 <= count <= MAX_TICKS*MAX_ORDINALS, "transfer_cap")
    _need(sys.byteorder == "little", "little_endian_host_required")
    _finite_f32_bytes(raw, count, "transfer_payload")
    # Mutable staging storage only; clone so no returned alias to input.
    cpu = torch.frombuffer(bytearray(raw), dtype=torch.float32, count=count).clone().reshape(shape)
    _need(cpu.is_contiguous() and _f32_cpu_le(cpu) == raw, "host_decode_bits")
    return cpu


def _sync(target):
    if target.type == "mps":
        torch.mps.synchronize()
    else:
        torch.cuda.synchronize(target)


def _device_le(t, shape, target):
    _tensor(t, shape, target, "device_readback_shape")
    return _f32_cpu_le(t.detach().to(device="cpu", non_blocking=False, copy=True).contiguous())


def _transfer(raw, shape, target):
    cpu = _cpu_from_le(raw, shape)
    dev = cpu.to(device=target, dtype=torch.float32, non_blocking=False, copy=True)
    _tensor(dev, shape, target, "accelerator_transfer_shape")
    _sync(target)
    _need(_device_le(dev, shape, target) == raw, "accelerator_transfer_bits")
    return dev


@dataclass(frozen=True, slots=True)
class DeviceOUState:
    device_name: str
    stream_sha256: str
    coefficient_sha256: str
    next_tick: int
    eta_pA: torch.Tensor
    state_sha256: str


@dataclass(frozen=True, slots=True)
class DeviceOUTrace:
    eta_left_pA: torch.Tensor
    applied_drive_pA: torch.Tensor | None
    final_state: DeviceOUState
    input_normal_sha256: str
    input_word_sha256: str
    input_draw_sha256: str
    input_drive_sha256: str | None


def _state_pin(name, stream, coeff, step, raw):
    return _seal(b"sealed-ou-device-state-v1\0", {
        "model": MODEL, "device": name, "stream_sha256": stream,
        "coefficient_sha256": coeff, "next_tick": step,
        "encoding": "little-endian-f32-latent-ordered-batch-one",
    }, raw)


def _check_state_metadata(state, expected, name, prep):
    start = prep.identity.start_tick
    if start == 0:
        _need(state is None and expected is None, "genesis_state")
        return
    _digest(expected, "expected_state_sha256")
    _need(type(state) is DeviceOUState and state.device_name == name
          and state.stream_sha256 == prep.stream_sha256
          and state.coefficient_sha256 == prep.coefficient_sha256
          and type(state.next_tick) is int and state.next_tick == start
          and state.state_sha256 == expected, "continuation_state_identity")


def _apply_drive(drive, eta, *, genesis):
    # Same left-held zero-lane rule as the CPU reference, without AdEx.
    return drive if genesis else torch.where(eta == 0, drive, drive + eta)


def run_sealed_ou_device_tile(
    tile: SealedNormalTile, *, expected_identity: WordTileIdentity,
    expected_word_sha256: str, expected_normal_sha256: str,
    coefficients: SealedOUCoefficients, expected_coefficient_sha256: str,
    device_name: str, initial_state: DeviceOUState | None = None,
    expected_initial_state_sha256: str | None = None,
    drive_le: bytes | None = None, expected_drive_sha256: str | None = None,
) -> DeviceOUTrace:
    """One tiny explicit accelerator component invocation, not a neuron run.

    Caller owns all authority and keeps input state exclusive/immutable during
    the synchronous invocation. Continuation is an in-memory boundary only,
    not a persistent checkpoint or stochastic-runtime schema.
    """
    name = _device_name(device_name)
    prep = prepare_sealed_ou_tile(
        tile, expected_identity=expected_identity, expected_word_sha256=expected_word_sha256,
        expected_normal_sha256=expected_normal_sha256, coefficients=coefficients,
        expected_coefficient_sha256=expected_coefficient_sha256,
        drive_le=drive_le, expected_drive_sha256=expected_drive_sha256)
    _check_state_metadata(initial_state, expected_initial_state_sha256, name, prep)
    target = _select_device(name)
    steps = prep.identity.steps
    width = len(prep.identity.logical_ordinals)
    lane_shape = (1, width)
    tile_shape = (steps, *lane_shape)
    start = prep.identity.start_tick
    stop = start+steps
    _need(stop <= _MAX_U64, "next_tick_boundary")
    with torch.no_grad():
        if initial_state is None:
            eta = torch.zeros(lane_shape, device=target, dtype=torch.float32)
            _need(_device_le(eta, lane_shape, target) == b"\0"*(4*width),
                  "genesis_zero_bits")
            initial_raw = None
        else:
            initial_raw = _device_le(initial_state.eta_pA, lane_shape, target)
            _need(_state_pin(name, prep.stream_sha256, prep.coefficient_sha256,
                             start, initial_raw) == expected_initial_state_sha256,
                  "continuation_state_bytes")
            eta = initial_state.eta_pA.detach().clone()
        z = _transfer(prep.draws_le, tile_shape, target)
        coeff = _transfer(prep.coefficient_bytes_le, (2,), target)
        drive = None if prep.drive_le is None else _transfer(prep.drive_le, tile_shape, target)
        a, b = coeff[0], coeff[1]
        _tensor(a, (), target, "decay_device")
        _tensor(b, (), target, "gain_device")
        left, applied = [], []
        for index in range(steps):
            _tensor(eta, lane_shape, target, "left_device_state")
            left.append(eta)
            if drive is not None:
                u = _apply_drive(drive[index], eta, genesis=(start+index == 0))
                _tensor(u, lane_shape, target, "applied_drive_device")
                applied.append(u)
            # Separate eager operations. No fused op, compilation or libm.
            p = torch.mul(a, eta)
            q = torch.mul(b, z[index])
            _tensor(p, lane_shape, target, "decay_product_device")
            _tensor(q, lane_shape, target, "innovation_product_device")
            eta = torch.add(p, q)
            _tensor(eta, lane_shape, target, "next_device_state")
        left_trace = torch.stack(left)
        drive_trace = torch.stack(applied) if drive is not None else None
        _sync(target)
        _device_le(left_trace, tile_shape, target)
        if drive_trace is not None:
            _device_le(drive_trace, tile_shape, target)
        final_raw = _device_le(eta, lane_shape, target)
        _need(_device_le(z, tile_shape, target) == prep.draws_le
              and _device_le(coeff, (2,), target) == prep.coefficient_bytes_le,
              "immutable_innovation_or_coefficient")
        if drive is not None:
            _need(_device_le(drive, tile_shape, target) == prep.drive_le, "immutable_drive")
        if initial_state is not None:
            _need(_device_le(initial_state.eta_pA, lane_shape, target) == initial_raw,
                  "immutable_initial_state")
        final_pin = _state_pin(name, prep.stream_sha256, prep.coefficient_sha256,
                               stop, final_raw)
        final = DeviceOUState(name, prep.stream_sha256, prep.coefficient_sha256,
                              stop, eta.detach().clone(), final_pin)
        _need(_device_le(final.eta_pA, lane_shape, target) == final_raw,
              "final_owned_state")
    return DeviceOUTrace(left_trace, drive_trace, final, prep.normal_sha256,
                         prep.word_sha256, sha256(prep.draws_le).hexdigest(),
                         prep.drive_sha256)
