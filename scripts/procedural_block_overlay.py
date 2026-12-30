"""Bounded synthetic block-address + exact sparse FP32 override proof.

No materialized global graph, real learning rule or production integration.
"""
from __future__ import annotations

from dataclasses import dataclass, asdict, field
from hashlib import sha1, sha256
from importlib import import_module
from itertools import islice
from pathlib import Path
import json
import struct

VERSION = "procedural-block-global-u64-override-v1"
PROOF_PATH = "scripts/procedural_connectivity_proof.py"
PROOF_BLOB = "4ed87c7163a0d342b087e2f433b02b7ce8269646"
PROOF_VERSION = "synthetic-fixed-degree-sha256-v1"
UINT64_MASK = (1 << 64) - 1
SEED_STRIDE = 0x9E3779B97F4A7C15  # odd; invertible modulo 2**64, not probabilistic identity
MAX_LOCAL_EDGES = 1_048_576
MAX_LOGICAL_EDGES = 10_000_000_000
MAX_BATCH = 4
MAX_STEP = (1 << 63) - 1
MAX_REQUEST = 256
MAX_OVERRIDES = 4096
MAX_GENERATED_SLOTS = 65536
MAGIC = b"ADLBDL01"
HEADER = struct.Struct("<8sB32sQI")
RECORD = struct.Struct("<QI")
DIGEST_BYTES = 32
MAX_FRAME_BYTES = HEADER.size + RECORD.size * MAX_OVERRIDES + DIGEST_BYTES


def _int(x, low, high):
    if type(x) is not int or not low <= x <= high:
        raise ValueError("integer outside admitted domain")
    return x


def _canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")


def _source():
    root = Path(__file__).resolve().parents[1]
    path = root / PROOF_PATH
    if not path.is_file() or path.stat().st_size > 1_000_000:
        raise ValueError("missing or oversized original proof source")
    raw = path.read_bytes()
    blob = sha1(b"blob " + str(len(raw)).encode("ascii") + b"\0" + raw).hexdigest()
    if blob != PROOF_BLOB:
        raise ValueError("original procedural proof source mismatch")
    mod = import_module("scripts.procedural_connectivity_proof")
    if Path(mod.__file__).resolve() != path.resolve() or mod.VERSION != PROOF_VERSION:
        raise ValueError("original procedural proof import mismatch")
    return mod


def _bits_valid(bits):
    _int(bits, 0, 0xFFFFFFFF)
    # IEEE binary32 [0,2] inclusive, allowing both +0 and -0 exactly.
    # Positive subnormals included; negative nonzero, NaN and infinities refused.
    if bits != 0x80000000 and bits > 0x40000000:
        raise ValueError("weight bits outside finite nonnegative domain")
    return bits


def _base_bits(integer_weight):
    _int(integer_weight, 4, 12)  # pinned generator's synthetic exact range
    return struct.unpack("<I", struct.pack("<f", integer_weight / 16.0))[0]


@dataclass(frozen=True)
class BlockLayout:
    n: int
    n_exc: int
    fanout: int
    blocks: int
    root_seed: int
    batch: int = 1

    def __post_init__(self):
        _int(self.n, 2, 4096)
        _int(self.n_exc, 1, self.n - 1)
        _int(self.fanout, 1, self.n - 1)
        _int(self.local_edges, 1, MAX_LOCAL_EDGES)
        _int(self.blocks, 1, MAX_LOGICAL_EDGES // self.local_edges)
        _int(self.root_seed, 0, UINT64_MASK)
        _int(self.batch, 1, MAX_BATCH)
        _int(self.packed_slots, 1, UINT64_MASK + 1)

    @property
    def local_edges(self):
        return self.n * self.fanout

    @property
    def logical_edges(self):
        return self.blocks * self.local_edges

    @property
    def packed_slots(self):
        return self.batch * self.logical_edges

    @property
    def namespace(self):
        identity = {"version": VERSION, "layout": asdict(self), "proof_version": PROOF_VERSION,
                    "proof_git_blob": PROOF_BLOB, "seed_stride": SEED_STRIDE,
                    "seed_rule": "add-odd-stride-mod-u64-v1",
                    "packed_id_rule": "batch-block-pre-slot-mixed-radix-v1",
                    "endpoints": "disjoint-equal-size-blocks-local-v1",
                    "base_weight": "generator-integer-times-1/16-fp32-v1"}
        return sha256(_canonical(identity)).digest()

    def block_seed(self, block):
        _int(block, 0, self.blocks - 1)
        return (self.root_seed + block * SEED_STRIDE) & UINT64_MASK

    def pack(self, batch, block, pre, slot):
        _int(batch, 0, self.batch - 1)
        _int(block, 0, self.blocks - 1)
        _int(pre, 0, self.n - 1)
        _int(slot, 0, self.fanout - 1)
        value = batch * self.logical_edges + block * self.local_edges + pre * self.fanout + slot
        return _int(value, 0, self.packed_slots - 1)

    def unpack(self, packed):
        _int(packed, 0, self.packed_slots - 1)
        batch, edge = divmod(packed, self.logical_edges)
        block, local = divmod(edge, self.local_edges)
        pre, slot = divmod(local, self.fanout)
        return batch, block, pre, slot


@dataclass(frozen=True)
class AddressedEdge:
    key: int
    batch: int
    block: int
    pre: int
    post: int
    inhibitory: bool
    delay: int
    base_bits: int


def _layout(layout):
    if type(layout) is not BlockLayout:
        raise ValueError("exact frozen block layout required")
    # Recheck bounded metadata when an overlay is admitted/restored.
    layout.__post_init__()
    return layout


def _base_records(layout, keys, maximum):
    """Prevalidate all packed IDs and total deterministic row-prefix work."""
    _layout(layout)
    if type(keys) is not tuple or len(keys) > maximum:
        raise ValueError("bounded tuple of packed IDs required")
    decoded = {}
    requested = {}
    for key in keys:
        batch, block, pre, slot = layout.unpack(key)
        decoded[key] = (batch, block, pre, slot)
        requested.setdefault((block, pre), set()).add(slot)
    if sum(max(slots) + 1 for slots in requested.values()) > MAX_GENERATED_SLOTS:
        raise ValueError("row prefix work exceeds bound")
    original = _source()
    bases = {}
    for (block, pre), slots in sorted(requested.items()):
        spec = original.Spec(layout.n, layout.n_exc, layout.fanout, layout.block_seed(block))
        seen = set()
        prefix = max(slots) + 1
        count = 0
        for i, edge in enumerate(islice(original.neighborhood(spec, pre), prefix)):
            if (edge.key != (pre, i) or type(edge.post) is not int
                    or not 0 <= edge.post < layout.n or edge.post == pre or edge.post in seen
                    or type(edge.inhibitory) is not bool or edge.inhibitory != (pre >= layout.n_exc)
                    or type(edge.delay) is not int or not 1 <= edge.delay <= 4):
                raise ValueError("original generated row violates pinned identity/domain")
            seen.add(edge.post)
            count += 1
            if i in slots:
                bases[(block, pre, i)] = (edge.post, edge.inhibitory, edge.delay, _base_bits(edge.base_weight))
        if count != prefix:
            raise ValueError("incomplete generated row prefix")
    result = {}
    for key, (batch, block, pre, slot) in decoded.items():
        post, inhibitory, delay, bits = bases[(block, pre, slot)]
        result[key] = AddressedEdge(key, batch, block, block * layout.n + pre,
                                    block * layout.n + post, inhibitory, delay, bits)
    return result


def gather_edges(layout, keys):
    """Bounded ordered metadata lookup; repeated keys and batch aliases permitted."""
    records = _base_records(layout, keys, MAX_REQUEST)
    return tuple(records[k] for k in keys)


@dataclass(frozen=True)
class BlockWeightOverlay:
    layout: BlockLayout
    step: int = 0
    overrides: tuple[tuple[int, int], ...] = ()
    _bound_namespace: bytes = field(init=False, repr=False, compare=False)

    def __post_init__(self):
        object.__setattr__(self, "_bound_namespace", _layout(self.layout).namespace)
        self._validate()

    def _validate(self):
        _layout(self.layout)
        if self.layout.namespace != self._bound_namespace:
            raise ValueError("overlay namespace changed")
        _int(self.step, 0, MAX_STEP)
        if type(self.overrides) is not tuple or len(self.overrides) > MAX_OVERRIDES:
            raise ValueError("sparse override bound exceeded")
        if self.step == 0 and self.overrides:
            raise ValueError("nonempty initial overlay")
        previous = -1
        keys = []
        for pair in self.overrides:
            if type(pair) is not tuple or len(pair) != 2:
                raise ValueError("invalid canonical override record")
            key, bits = pair
            self.layout.unpack(key)
            _bits_valid(bits)
            if key <= previous:
                raise ValueError("override keys must be strictly increasing")
            previous = key
            keys.append(key)
        base = _base_records(self.layout, tuple(keys), MAX_OVERRIDES)
        for key, bits in self.overrides:
            edge = base[key]
            if edge.inhibitory or bits == edge.base_bits:
                raise ValueError("immutable inhibition or redundant base override")

    def apply(self, step, updates):
        """Return a new exact state; no mutation, no partial apply, no skipped/replayed step."""
        self._validate()
        _int(step, 1, MAX_STEP)
        if step != self.step + 1:
            raise ValueError("overlay step must advance exactly once")
        if type(updates) is not tuple or len(updates) > MAX_REQUEST:
            raise ValueError("bounded tuple of updates required")
        seen = set()
        for item in updates:
            if type(item) is not tuple or len(item) != 2:
                raise ValueError("invalid update record")
            key, bits = item
            self.layout.unpack(key)
            _bits_valid(bits)
            if key in seen:
                raise ValueError("duplicate update key")
            seen.add(key)
        records = _base_records(self.layout, tuple(key for key, _ in updates), MAX_REQUEST)
        # All requested domains validated before any staged update.
        for key, bits in updates:
            edge = records[key]
            if edge.inhibitory and bits != edge.base_bits:
                raise ValueError("immutable inhibitory base")
        staged = dict(self.overrides)
        for key, bits in updates:
            if bits == records[key].base_bits:
                staged.pop(key, None)
            else:
                staged[key] = bits
        # The constructor revalidates the bounded complete candidate; on refusal
        # the prior frozen state and its exact checkpoint remain unchanged.
        return BlockWeightOverlay(self.layout, step, tuple(sorted(staged.items())))

    def gather_bits(self, keys):
        self._validate()
        bases = _base_records(self.layout, keys, MAX_REQUEST)
        overrides = dict(self.overrides)
        return tuple(overrides.get(key, bases[key].base_bits) for key in keys)

    def checkpoint(self):
        self._validate()
        head = HEADER.pack(MAGIC, 1, self.layout.namespace, self.step, len(self.overrides))
        payload = b"".join(RECORD.pack(key, bits) for key, bits in self.overrides)
        body = head + payload
        return body + sha256(body).digest()

    @classmethod
    def restore(cls, raw, expected_layout, expected_step):
        if cls is not BlockWeightOverlay:
            raise ValueError("exact overlay class required")
        _layout(expected_layout)
        _int(expected_step, 0, MAX_STEP)
        if type(raw) is not bytes or not HEADER.size + DIGEST_BYTES <= len(raw) <= MAX_FRAME_BYTES:
            raise ValueError("invalid bounded checkpoint size")
        magic, version, namespace, step, size = HEADER.unpack_from(raw)
        if (magic != MAGIC or version != 1 or namespace != expected_layout.namespace
                or step != expected_step or size > MAX_OVERRIDES
                or len(raw) != HEADER.size + size * RECORD.size + DIGEST_BYTES):
            raise ValueError("checkpoint binding/length mismatch")
        if sha256(raw[:-DIGEST_BYTES]).digest() != raw[-DIGEST_BYTES:]:
            raise ValueError("checkpoint checksum mismatch")
        values = tuple(RECORD.unpack_from(raw, HEADER.size + i * RECORD.size) for i in range(size))
        state = cls(expected_layout, expected_step, values)
        if state.checkpoint() != raw:
            raise ValueError("noncanonical checkpoint representation")
        return state
