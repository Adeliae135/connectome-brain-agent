"""Canonical host-only Box-Muller transform for sealed Philox word tiles.

Produces finite little-endian binary32 standardized innovation bytes. It does
not integrate OU state, generate RNG words, touch global RNG, or run a native
kernel. Host libm results are not promised bitwise reproducible across hosts.
"""
from dataclasses import dataclass
from hashlib import sha256
import json
import math
import platform
import struct
import sys

WORD_ALGORITHM = "philox4x32-10"
COUNTER_LAYOUT = "ordinal20-domain12-trial32-tick64-low-first-v1"
PROVIDER_SOURCE_SHA256 = "16529b0229dc672502a9f08a0645607a11781bbe20e3bf58cae2c4cb12b85fb0"
TRANSFORM = "box-muller-midpoint-u32-f64-host-to-f32-le-v1"
UNITS = "dimensionless_standardized_innovation"
MAX_ORDINAL = (1 << 20) - 1
MAX_DRAW_DOMAIN = (1 << 12) - 1
MAX_U32 = (1 << 32) - 1
MAX_U64 = (1 << 64) - 1
MAX_TILE_BLOCKS = 65_536
WORD_BLOCK_BYTES = 16
DRAW_BYTES = 4
_TWO_PI = float.fromhex("0x1.921fb54442d18p+2")
_U32_SCALE = 2.0 ** -32
# Conservative finite support guard for the midpoint transform.
_MAX_ABS_DRAW = 6.764
_WORDS = struct.Struct("<4I")
_DRAW = struct.Struct("<f")
_LENGTH = struct.Struct(">Q")


class InnovationError(ValueError):
    """An invalid or incompatible identity, payload, provenance or seal."""


def _need(ok, reason):
    if not ok:
        raise InnovationError(reason)


def _uint(value, limit, label):
    _need(type(value) is int and 0 <= value <= limit, label)
    return value


def _digest(value, label):
    _need(type(value) is str and len(value) == 64
          and all(c in "0123456789abcdef" for c in value), label)
    return value


@dataclass(frozen=True, slots=True)
class WordTileIdentity:
    """External canonical roster and Philox address, not run authorization."""
    key: tuple[int, int]
    trial_id: int
    draw_domain: int
    roster_sha256: str
    logical_ordinals: tuple[int, ...]
    start_tick: int
    steps: int
    enabled: bool = True

    def __post_init__(self):
        _identity(self)


def _identity(identity):
    _need(type(identity) is WordTileIdentity, "identity_type")
    k = identity.key
    _need(type(k) is tuple and len(k) == 2, "key_shape")
    for limb in k:
        _uint(limb, MAX_U32, "key_limb")
    _uint(identity.trial_id, MAX_U32, "trial_id")
    _uint(identity.draw_domain, MAX_DRAW_DOMAIN, "draw_domain")
    _digest(identity.roster_sha256, "roster_sha256")
    ids = identity.logical_ordinals
    _need(type(ids) is tuple and 0 < len(ids) <= MAX_TILE_BLOCKS, "ordinal_count")
    for i in ids:
        _uint(i, MAX_ORDINAL, "logical_ordinal")
    _need(len(set(ids)) == len(ids), "duplicate_ordinal")
    start = _uint(identity.start_tick, MAX_U64, "start_tick")
    steps = _uint(identity.steps, MAX_TILE_BLOCKS, "steps")
    _need(0 < steps and steps * len(ids) <= MAX_TILE_BLOCKS, "tile_block_limit")
    _need(start + steps <= MAX_U64, "next_tick_boundary")
    _need(type(identity.enabled) is bool, "enabled_type")
    return steps * len(ids)


def _identity_dict(identity):
    return {
        "word_algorithm": WORD_ALGORITHM,
        "counter_layout": COUNTER_LAYOUT,
        "provider_source_sha256": PROVIDER_SOURCE_SHA256,
        "key_low_first": list(identity.key),
        "trial_id": identity.trial_id,
        "draw_domain": identity.draw_domain,
        "roster_sha256": identity.roster_sha256,
        "logical_ordinals": list(identity.logical_ordinals),
        "start_tick": identity.start_tick,
        "stop_tick": identity.start_tick + identity.steps,
        "steps": identity.steps,
        "words_shape": [identity.steps, len(identity.logical_ordinals), 4],
        "enabled": identity.enabled,
    }


def _seal(domain, metadata, payload):
    raw = json.dumps(metadata, ensure_ascii=True, sort_keys=True,
                     separators=(",", ":"), allow_nan=False).encode("ascii")
    h = sha256(domain)
    h.update(_LENGTH.pack(len(raw)))
    h.update(raw)
    h.update(_LENGTH.pack(len(payload)))
    h.update(payload)
    return h.hexdigest()


def word_tile_sha256(identity: WordTileIdentity, words_le: bytes | None) -> str:
    """Bind the exact supplied word bytes and address, not prove their origin."""
    blocks = _identity(identity)
    if identity.enabled:
        _need(type(words_le) is bytes and len(words_le) == blocks * WORD_BLOCK_BYTES,
              "word_payload_shape")
        payload = words_le
    else:
        _need(words_le is None, "disabled_word_payload")
        payload = b""
    meta = _identity_dict(identity)
    meta["encoding"] = "little-endian-u32"
    return _seal(b"stochastic-word-tile-v1\0", meta, payload)


@dataclass(frozen=True, slots=True)
class HostMathIdentity:
    # External reviewer must bind the real implementation and libm receipt.
    implementation_sha256: str
    libm_receipt_sha256: str
    observed_context: tuple[str, ...]

    def __post_init__(self):
        _math_identity(self)


def _math_identity(provenance):
    _need(type(provenance) is HostMathIdentity, "host_math_identity_type")
    _digest(provenance.implementation_sha256, "implementation_sha256")
    _digest(provenance.libm_receipt_sha256, "libm_receipt_sha256")
    context = provenance.observed_context
    _need(type(context) is tuple and len(context) == 7
          and all(type(s) is str and 0 < len(s) <= 4096
                  and s.isascii() and "\0" not in s for s in context),
          "host_math_context_shape")


def _host_context():
    # Observed interpreter/OS context only, not authenticated libm identity.
    _need((sys.float_info.radix, sys.float_info.mant_dig,
           sys.float_info.max_exp, sys.float_info.rounds) == (2, 53, 1024, 1)
          and _DRAW.size == 4, "unsupported_float_context")
    return (sys.implementation.name, sys.version,
            sys.implementation.cache_tag or "unreported",
            platform.system(), platform.release(), platform.machine(), sys.byteorder)


def capture_host_math_identity(*, implementation_sha256, libm_receipt_sha256):
    """Bind supplied reviewed provenance to the observed generating context.

    This function does not read libraries, inspect private paths, or attest
    that an external digest is genuine. The caller must establish provenance.
    """
    return HostMathIdentity(implementation_sha256, libm_receipt_sha256,
                            _host_context())


def open_uniform_u32(word):
    """Exactly representable binary64 midpoint in [2^-33, 1-2^-33]."""
    word = _uint(word, MAX_U32, "uniform_word")
    return (word + 0.5) * _U32_SCALE


def _normal_from_pair(w0, w1):
    # Two fixed words, one normal-like draw, no spare state or rejection.
    u0 = (w0 + 0.5) * _U32_SCALE
    u1 = (w1 + 0.5) * _U32_SCALE
    radius = math.sqrt(-2.0 * math.log(u0))
    angle = _TWO_PI * u1
    z = radius * math.cos(angle)
    _need(math.isfinite(z) and abs(z) <= _MAX_ABS_DRAW, "nonfinite_normal_draw")
    return z


@dataclass(frozen=True, slots=True)
class SealedNormalTile:
    identity: WordTileIdentity
    source_word_sha256: str
    provenance: HostMathIdentity
    draws_le: bytes
    draws_sha256: str
    seal_sha256: str


def _normal_payload(identity, draws_le):
    blocks = _identity(identity)
    _need(identity.enabled, "disabled_normal_tile")
    _need(type(draws_le) is bytes and len(draws_le) == blocks * DRAW_BYTES,
          "normal_payload_shape")
    for (value,) in _DRAW.iter_unpack(draws_le):
        _need(math.isfinite(value) and abs(value) <= _MAX_ABS_DRAW,
              "nonfinite_normal_payload")


def _normal_meta(identity, source_word_sha256, provenance, draws_sha256):
    _digest(source_word_sha256, "source_word_sha256")
    _digest(draws_sha256, "draws_sha256")
    _math_identity(provenance)
    meta = _identity_dict(identity)
    meta.update({
        "transform": TRANSFORM, "two_pi_hex": "0x1.921fb54442d18p+2",
        "used_word_lanes": [0, 1], "encoding": "little-endian-float32",
        "units": UNITS,
        "draws_shape": [identity.steps, 1, len(identity.logical_ordinals)],
        "source_word_sha256": source_word_sha256, "draws_sha256": draws_sha256,
        "implementation_sha256": provenance.implementation_sha256,
        "libm_receipt_sha256": provenance.libm_receipt_sha256,
        "observed_context": list(provenance.observed_context),
    })
    return meta


def _normal_seal(identity, source_word_sha256, provenance, draws_le, draws_sha256):
    return _seal(b"stochastic-normal-tile-v1\0",
                 _normal_meta(identity, source_word_sha256, provenance, draws_sha256),
                 draws_le)


def transform_word_tile(identity: WordTileIdentity, words_le: bytes | None, *,
                        expected_word_sha256: str,
                        provenance: HostMathIdentity | None) -> SealedNormalTile | None:
    """Generate from independently sealed model-only word input.

    Disabled requests must have no word payload and no math provenance;
    validate their explicit input seal, then return None before host math,
    context probing or draw-buffer allocation. An external scope owner,
    not this arithmetic module, decides when a new transform is authorized.
    """
    expected = _digest(expected_word_sha256, "expected_word_sha256")
    actual = word_tile_sha256(identity, words_le)
    _need(actual == expected, "word_tile_seal_mismatch")
    if not identity.enabled:
        _need(provenance is None, "disabled_math_provenance")
        return None
    _math_identity(provenance)
    _need(provenance.observed_context == _host_context(), "host_math_context_mismatch")
    blocks = identity.steps * len(identity.logical_ordinals)
    out = bytearray(blocks * DRAW_BYTES)
    offset = 0
    for w0, w1, unused2, unused3 in _WORDS.iter_unpack(words_le):
        # One and only one rounded binary32 sample per four-word block.
        _DRAW.pack_into(out, offset, _normal_from_pair(w0, w1))
        offset += DRAW_BYTES
    draws = bytes(out)
    _normal_payload(identity, draws)
    digest = sha256(draws).hexdigest()
    seal = _normal_seal(identity, actual, provenance, draws, digest)
    return SealedNormalTile(identity, actual, provenance, draws, digest, seal)


def verify_normal_tile(tile: SealedNormalTile, *, expected_identity: WordTileIdentity,
                       expected_word_sha256: str, expected_normal_sha256: str) -> bytes:
    """Verify exact supplied draw bytes against independent expected seals.

    No transform, host context match or RNG output regeneration on consumer.
    An external authority must establish approved upstream words, transform
    custody and the expected output seal before access to outcomes.
    """
    _need(type(tile) is SealedNormalTile, "normal_tile_type")
    _identity(expected_identity)
    _identity(tile.identity)
    _need(tile.identity == expected_identity, "normal_identity_mismatch")
    _digest(expected_word_sha256, "expected_word_sha256")
    _digest(expected_normal_sha256, "expected_normal_sha256")
    _digest(tile.source_word_sha256, "source_word_sha256")
    _digest(tile.draws_sha256, "draws_sha256")
    _digest(tile.seal_sha256, "seal_sha256")
    _need(tile.source_word_sha256 == expected_word_sha256, "source_word_seal_mismatch")
    _normal_payload(tile.identity, tile.draws_le)
    _math_identity(tile.provenance)
    digest = sha256(tile.draws_le).hexdigest()
    _need(tile.draws_sha256 == digest, "normal_payload_digest_mismatch")
    seal = _normal_seal(tile.identity, tile.source_word_sha256, tile.provenance,
                        tile.draws_le, digest)
    _need(tile.seal_sha256 == seal == expected_normal_sha256, "normal_tile_seal_mismatch")
    return tile.draws_le
