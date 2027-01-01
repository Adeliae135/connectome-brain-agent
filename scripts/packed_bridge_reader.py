"""Read-only packed weight lookup on an already-admitted #642 synthetic frame."""
from __future__ import annotations

from dataclasses import dataclass, field
from hashlib import sha1, sha256
from importlib import import_module
from pathlib import Path

_BRIDGE_PATH = "scripts/procedural_bridge_manifest.py"
_BRIDGE_BLOB = "c8493128028e90937aef43b8c50523de794c48f1"


def _bridge():
    path = Path(__file__).resolve().parents[1] / _BRIDGE_PATH
    if not path.is_file() or path.stat().st_size > 1_000_000:
        raise ValueError("original bounded bridge source required")
    source = path.read_bytes()
    if sha1(b"blob " + str(len(source)).encode("ascii") + b"\0" + source).hexdigest() != _BRIDGE_BLOB:
        raise ValueError("original bridge source mismatch")
    module = import_module("scripts.procedural_bridge_manifest")
    if Path(module.__file__).resolve() != path.resolve():
        raise ValueError("original bridge import mismatch")
    return module


def _word(raw, record, start, count, key, fallback):
    """Lower-bound over a sorted, admitted region of little-endian <QI records."""
    lo, hi = 0, count
    while lo < hi:
        mid = (lo + hi) // 2
        midkey, bits = record.unpack_from(raw, start + mid * record.size)
        if midkey < key:
            lo = mid + 1
        elif midkey > key:
            hi = mid
        else:
            return bits  # exact integer word, including both signed zeros
    return fallback


@dataclass(frozen=True, slots=True, eq=False)
class PackedBridgeReader:
    """Freeze a bounded existing frame for inference-only bit reads; no updates."""
    raw: bytes = field(repr=False)
    manifest: object
    step: int
    _admitted_seal: bytes = field(init=False, repr=False)

    def __post_init__(self):
        if type(self) is not PackedBridgeReader:
            raise ValueError("exact packed reader required")
        # All semantic and structural admission, cumulative counts, source
        # identity, and exact canonical reserialization are the existing codec's.
        bridge = _bridge()
        bridge.BridgedWeightState.restore(self.raw, self.manifest, self.step)
        object.__setattr__(self, "_admitted_seal", self.raw[-bridge.DIGEST_BYTES:])

    def gather_bits(self, keys):
        bridge = _bridge()
        local = bridge._local()
        m = bridge._manifest(self.manifest)
        bridge._int(self.step, 0, bridge.MAX_STEP)
        raw = self.raw
        if type(raw) is not bytes:
            raise ValueError("immutable admitted frame required")
        view = memoryview(raw)
        # Rebinding public dataclass fields outside the frozen contract is not
        # supported. These checks additionally prevent accidental cached-state
        # drift without constructing a second full bytes string for the digest.
        if (len(raw) < bridge.HEADER.size + local.HEADER.size + local.DIGEST_BYTES + bridge.DIGEST_BYTES
                or len(raw) > bridge.HEADER.size + local.MAX_FRAME_BYTES + bridge.MAX_BRIDGE_OVERRIDES * bridge.RECORD.size + bridge.DIGEST_BYTES
                or view[-bridge.DIGEST_BYTES:] != self._admitted_seal
                or sha256(view[:-bridge.DIGEST_BYTES]).digest() != self._admitted_seal):
            raise ValueError("packed frame no longer matches admission")
        _, _, namespace, step, local_len, nb = bridge.HEADER.unpack_from(raw)
        if namespace != m.namespace or self.step != step:
            raise ValueError("packed reader manifest or step changed")
        _, _, _, _, nl = local.HEADER.unpack_from(raw, bridge.HEADER.size)
        ls = bridge.HEADER.size + local.HEADER.size
        bs = bridge.HEADER.size + local_len
        lk, bk = bridge._keys(m, keys)
        # Generate the same full requested-key base sets as the reference,
        # including keys with overrides: its per-row-prefix work limits remain.
        lb = local._base_records(m.layout, lk, local.MAX_REQUEST)
        bb = bridge._bridge_records(m, bk, bridge.MAX_REQUEST)
        return tuple(_word(raw, local.RECORD, ls, nl, k, lb[k].base_bits)
                     if k < m.first_id else
                     _word(raw, bridge.RECORD, bs, nb, k, bb[k].base_bits)
                     for k in keys)
