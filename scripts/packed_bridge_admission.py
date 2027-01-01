"""Prospective direct admission diagnostic for #642 frames; no runtime wiring."""
from __future__ import annotations

from hashlib import sha256
from scripts.packed_bridge_reader import _bridge


def _records(raw, start, count, record, decode, valid_bits, generate):
    # Preserve whole-partition generation and its global row-prefix cap.
    keys = []
    previous = -1
    for i in range(count):
        key, bits = record.unpack_from(raw, start + i * record.size)
        decode(key)
        valid_bits(bits)
        if key <= previous:
            raise ValueError("strictly increasing override IDs required")
        previous = key
        keys.append(key)
    bases = generate(tuple(keys))
    for i in range(count):
        key, bits = record.unpack_from(raw, start + i * record.size)
        edge = bases[key]
        if edge.inhibitory or bits == edge.base_bits:
            raise ValueError("immutable inhibition or redundant override")


def validate_bridge_frame_packed(raw, expected_manifest, expected_step):
    """Admit or refuse; never return an executable/mutable state or reader."""
    bridge = _bridge()  # existing exact #651 bridge-source identity check
    m = bridge._manifest(expected_manifest)
    bridge._int(expected_step, 0, bridge.MAX_STEP)
    local = bridge._local()
    min_bytes = bridge.HEADER.size + local.HEADER.size + local.DIGEST_BYTES + bridge.DIGEST_BYTES
    max_bytes = bridge.HEADER.size + local.MAX_FRAME_BYTES + bridge.RECORD.size * bridge.MAX_BRIDGE_OVERRIDES + bridge.DIGEST_BYTES
    if type(raw) is not bytes or not min_bytes <= len(raw) <= max_bytes:
        raise ValueError("invalid bounded combined frame size")
    magic, version, namespace, step, local_len, nb = bridge.HEADER.unpack_from(raw)
    if (magic != bridge.MAGIC or version != 1 or namespace != m.namespace
            or step != expected_step
            or not local.HEADER.size + local.DIGEST_BYTES <= local_len <= local.MAX_FRAME_BYTES
            or nb > bridge.MAX_BRIDGE_OVERRIDES
            or len(raw) != bridge.HEADER.size + local_len + nb * bridge.RECORD.size + bridge.DIGEST_BYTES):
        raise ValueError("combined checkpoint binding/length mismatch")
    view = memoryview(raw)
    if sha256(view[:-bridge.DIGEST_BYTES]).digest() != view[-bridge.DIGEST_BYTES:]:
        raise ValueError("combined checkpoint checksum mismatch")

    start = bridge.HEADER.size
    end = start + local_len
    layout = local._layout(m.layout)
    local._int(expected_step, 0, local.MAX_STEP)
    lmagic, lversion, lns, lstep, nl = local.HEADER.unpack_from(raw, start)
    if (lmagic != local.MAGIC or lversion != 1 or lns != layout.namespace
            or lstep != expected_step or nl > local.MAX_OVERRIDES
            or local_len != local.HEADER.size + nl * local.RECORD.size + local.DIGEST_BYTES):
        raise ValueError("local checkpoint binding/length mismatch")
    if sha256(view[start:end-local.DIGEST_BYTES]).digest() != view[end-local.DIGEST_BYTES:end]:
        raise ValueError("local checkpoint checksum mismatch")
    if lstep == 0 and nl:
        raise ValueError("nonempty initial overlay")
    _records(raw, start + local.HEADER.size, nl, local.RECORD,
             layout.unpack, local._bits_valid,
             lambda keys: local._base_records(layout, keys, local.MAX_OVERRIDES))
    if step == 0 and nb:
        raise ValueError("nonempty initial bridge overlay")
    if nl > step * local.MAX_REQUEST:
        raise ValueError("local override count exceeds cumulative write budget")
    if nl + nb > step * bridge.MAX_REQUEST:
        raise ValueError("combined override count exceeds cumulative write budget")
    _records(raw, end, nb, bridge.RECORD, m.unpack, local._bits_valid,
             lambda keys: bridge._bridge_records(m, keys, bridge.MAX_BRIDGE_OVERRIDES))
    # Reassert immutable binding after semantic checks. Fixed canonical structs
    # consume all bytes with no padding, so valid fields and exact seals fully
    # determine the same serialization under the reviewed source pins.
    if bridge._manifest(m).namespace != namespace or local._layout(layout).namespace != lns:
        raise ValueError("checkpoint binding changed during admission")
