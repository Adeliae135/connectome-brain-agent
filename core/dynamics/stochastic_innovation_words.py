"""Bounded stateless Philox4x32-10 *word* source for fabricated innovations.

This module generates only unsigned integer words. It does not sample a normal
distribution, update an OU process, alter a neuron, or wire any native backend.
The independent implementation follows the Random123 algorithm and upstream
known-answer vectors documented in STOCHASTIC_INNOVATION_WORDS_DRAFT.md.
"""
from dataclasses import dataclass
from struct import Struct

ALGORITHM = "philox4x32-10"
COUNTER_LAYOUT = "ordinal20-domain12-trial32-tick64-low-first-v1"
MAX_ORDINAL = (1 << 20) - 1
MAX_DRAW_DOMAIN = (1 << 12) - 1
MAX_U32 = (1 << 32) - 1
MAX_U64 = (1 << 64) - 1
MAX_TILE_BLOCKS = 65_536
WORDS_PER_BLOCK = 4
BYTES_PER_BLOCK = 16

_M0, _M1 = 0xD2511F53, 0xCD9E8D57
_W0, _W1 = 0x9E3779B9, 0xBB67AE85
_PACK = Struct("<4I")

__all__ = (
    "ALGORITHM", "COUNTER_LAYOUT", "MAX_ORDINAL", "MAX_DRAW_DOMAIN",
    "MAX_U32", "MAX_U64", "MAX_TILE_BLOCKS", "WORDS_PER_BLOCK",
    "BYTES_PER_BLOCK", "InnovationWordSpec", "key_from_u64",
    "counter_words", "philox4x32_10", "words_at", "tile_words_le",
)


def _uint(value, maximum, label):
    if type(value) is not int:
        raise TypeError(f"{label} must be an exact int")
    if not 0 <= value <= maximum:
        raise ValueError(f"{label} out of range")
    return value


def _tuple_u32(value, length, label):
    if type(value) is not tuple:
        raise TypeError(f"{label} must be a tuple")
    if len(value) != length:
        raise ValueError(f"{label} must contain {length} words")
    for v in value:
        _uint(v, MAX_U32, label)
    return value


def key_from_u64(seed):
    """An explicit u64 key, low word first; not a Python or torch RNG seed."""
    seed = _uint(seed, MAX_U64, "seed")
    return seed & MAX_U32, seed >> 32


def counter_words(*, logical_ordinal, trial_id, absolute_tick, draw_domain):
    """Pack one raw 128-bit address; no hashed/truncated IDs or ring clock."""
    ordinal = _uint(logical_ordinal, MAX_ORDINAL, "logical_ordinal")
    trial = _uint(trial_id, MAX_U32, "trial_id")
    tick = _uint(absolute_tick, MAX_U64, "absolute_tick")
    domain = _uint(draw_domain, MAX_DRAW_DOMAIN, "draw_domain")
    return ordinal | (domain << 20), trial, tick & MAX_U32, tick >> 32


def _rounds(counter, key):
    # Called only with already checked unsigned limbs. Python multiplication
    # retains the whole 64-bit unsigned product; masking affects only low limbs.
    a, b, c, d = counter
    k0, k1 = key
    for r in range(10):
        p0 = _M0 * a
        p1 = _M1 * c
        a, b, c, d = ((p1 >> 32) ^ b ^ k0, p1 & MAX_U32,
                      (p0 >> 32) ^ d ^ k1, p0 & MAX_U32)
        if r != 9:
            k0 = (k0 + _W0) & MAX_U32
            k1 = (k1 + _W1) & MAX_U32
    return a, b, c, d


def philox4x32_10(counter, key):
    """Raw standard Philox4x32-10 exact block (4 u32), with strict limb types."""
    return _rounds(_tuple_u32(counter, 4, "counter"),
                   _tuple_u32(key, 2, "key"))


def _validate_fields(key, trial_id, draw_domain, enabled):
    _tuple_u32(key, 2, "key")
    _uint(trial_id, MAX_U32, "trial_id")
    _uint(draw_domain, MAX_DRAW_DOMAIN, "draw_domain")
    if type(enabled) is not bool:
        raise TypeError("enabled must be an exact bool")


@dataclass(frozen=True, slots=True)
class InnovationWordSpec:
    """Explicit immutable stream address identity, not a run authorization.

    Ordinals are assigned by the caller's frozen logical roster. The same
    key/trial/domain/tick/ordinal intentionally addresses the same words.
    A distinct trial or domain must be allocated explicitly when independence
    is wanted. This provider does not deduplicate scientific scopes globally.
    """
    key: tuple[int, int]
    trial_id: int
    draw_domain: int
    enabled: bool = True

    def __post_init__(self):
        _validate_fields(self.key, self.trial_id, self.draw_domain, self.enabled)


def _check_spec(spec):
    if type(spec) is not InnovationWordSpec:
        raise TypeError("spec must be an exact InnovationWordSpec")
    # Revalidate at use, rather than relying only on normal frozen assignment.
    _validate_fields(spec.key, spec.trial_id, spec.draw_domain, spec.enabled)


def words_at(spec, logical_ordinal, absolute_tick):
    """Read one raw word block, or None from an explicitly disabled stream.

    Raw random access includes the largest u64 tick for known-address testing.
    A simulation tile has the stronger next-boundary constraint below.
    """
    _check_spec(spec)
    counter = counter_words(logical_ordinal=logical_ordinal,
                            trial_id=spec.trial_id,
                            absolute_tick=absolute_tick,
                            draw_domain=spec.draw_domain)
    if not spec.enabled:
        return None
    return _rounds(counter, spec.key)


def _tile_address(logical_ordinals, start_tick, steps):
    if type(logical_ordinals) is not tuple:
        raise TypeError("logical_ordinals must be an immutable tuple")
    count = len(logical_ordinals)
    if not 1 <= count <= MAX_TILE_BLOCKS:
        raise ValueError("ordinal count outside bounded tile")
    for ordinal in logical_ordinals:
        _uint(ordinal, MAX_ORDINAL, "logical_ordinal")
    if len(set(logical_ordinals)) != count:
        raise ValueError("duplicate logical ordinal in tile")
    start = _uint(start_tick, MAX_U64, "start_tick")
    steps = _uint(steps, MAX_TILE_BLOCKS, "steps")
    if steps == 0 or steps*count > MAX_TILE_BLOCKS:
        raise ValueError("tile block count outside bound")
    # The logical boundary after the tile must itself be representable as u64.
    # Hence a nonempty tile cannot include raw address MAX_U64.
    end = start + steps
    if end > MAX_U64:
        raise ValueError("tile next logical boundary out of range")
    return start, end, count


def tile_words_le(spec, logical_ordinals, start_tick, steps):
    """Bounded immutable little-endian bytes, or None (disabled, no word buffer).

    Byte layout is [absolute tick increasing, supplied logical ordinal order,
    four words in standard Philox order], each word little-endian u32.
    Maximum 65,536 blocks and 1,048,576 payload bytes per request. Time
    partitioning concatenates byte-for-byte for the same ordinal order.
    Reordering/partitioning logical IDs changes only the column placement.
    No external source, global RNG, float or normal-transform operations.
    """
    _check_spec(spec)
    start, end, count = _tile_address(logical_ordinals, start_tick, steps)
    if not spec.enabled:
        return None
    out = bytearray((end-start)*count*BYTES_PER_BLOCK)
    prefix = spec.draw_domain << 20
    offset = 0
    for tick in range(start, end):
        low, high = tick & MAX_U32, tick >> 32
        for ordinal in logical_ordinals:
            counter = ordinal | prefix, spec.trial_id, low, high
            _PACK.pack_into(out, offset, *_rounds(counter, spec.key))
            offset += BYTES_PER_BLOCK
    return bytes(out)
