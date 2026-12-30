"""Opt-in synthetic procedural cross-block bridge manifest and weight checkpoint."""
from __future__ import annotations

from bisect import bisect_right
from dataclasses import asdict, dataclass, field
from hashlib import sha1, sha256
from importlib import import_module
from pathlib import Path
import json
import struct

VERSION = "procedural-cross-block-bridge-v1"
LOCAL_PATH = "scripts/procedural_block_overlay.py"
LOCAL_BLOB = "bc0890257b11e850b98bf967b93b142c2da27436"
MAX_RULES = 128
MAX_BRIDGE_FANOUT = 64
MAX_TOTAL_OUTDEGREE = 4096
MAX_BRIDGE_INCOMING_BOUND = 4096
MAX_BRIDGE_EDGES = 1_048_576
MAX_BRIDGE_OVERRIDES = 4096
MAX_REQUEST = 256
MAX_PREFIX_SLOTS = 65536
MAX_STEP = (1 << 63) - 1
MAX_U64 = (1 << 64) - 1
MAGIC = b"ADLBRG01"
HEADER = struct.Struct("<8sB32sQII")
RECORD = struct.Struct("<QI")
DIGEST_BYTES = 32


def _int(x, lo, hi):
    if type(x) is not int or not lo <= x <= hi:
        raise ValueError("integer outside bridge domain")
    return x


def _canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")


def _local():
    root = Path(__file__).resolve().parents[1]
    path = root / LOCAL_PATH
    if not path.is_file() or path.stat().st_size > 1_000_000:
        raise ValueError("exact prior local block overlay required")
    raw = path.read_bytes()
    if sha1(b"blob " + str(len(raw)).encode("ascii") + b"\0" + raw).hexdigest() != LOCAL_BLOB:
        raise ValueError("prior local block source mismatch")
    mod = import_module("scripts.procedural_block_overlay")
    if Path(mod.__file__).resolve() != path.resolve():
        raise ValueError("prior local block import mismatch")
    return mod


@dataclass(frozen=True)
class BridgeRule:
    source_block: int
    destination_block: int
    source_inhibitory: bool
    fanout: int
    delay: int  # fixed integral integration-step delay for this synthetic rule


@dataclass(frozen=True)
class BridgeManifest:
    layout: object  # exact prior pinned BlockLayout, checked before use
    rules: tuple[BridgeRule, ...]

    def __post_init__(self):
        mod = _local()
        mod._layout(self.layout)
        if type(self.rules) is not tuple or not 1 <= len(self.rules) <= MAX_RULES:
            raise ValueError("nonempty bounded canonical bridge rules required")
        previous = None
        out = {}
        incoming_bound = {}
        total = 0
        for rule in self.rules:
            if type(rule) is not BridgeRule:
                raise ValueError("exact bridge rule required")
            _int(rule.source_block, 0, self.layout.blocks - 1)
            _int(rule.destination_block, 0, self.layout.blocks - 1)
            if rule.source_block == rule.destination_block or type(rule.source_inhibitory) is not bool:
                raise ValueError("bridge must join distinct blocks with explicit polarity")
            _int(rule.fanout, 1, min(MAX_BRIDGE_FANOUT, self.layout.n))
            _int(rule.delay, 1, 4)
            key = (rule.source_block, rule.destination_block, rule.source_inhibitory)
            if previous is not None and key <= previous:
                raise ValueError("strict canonical ordered unique bridge rule keys required")
            previous = key
            first, end = self._source_range(rule)
            count = end - first
            total += count * rule.fanout
            out_key = (rule.source_block, rule.source_inhibitory)
            out[out_key] = out.get(out_key, 0) + rule.fanout
            # Distinct targets within a row => each possible destination receives
            # at most one edge per admitted source in this rule.
            target = rule.destination_block
            incoming_bound[target] = incoming_bound.get(target, 0) + count
        if total > MAX_BRIDGE_EDGES or any(v > MAX_BRIDGE_FANOUT or
                self.layout.fanout + v > MAX_TOTAL_OUTDEGREE for v in out.values()):
            raise ValueError("bridge edge/outdegree bound exceeded")
        if any(v > MAX_BRIDGE_INCOMING_BOUND for v in incoming_bound.values()):
            raise ValueError("conservative destination in-degree bound exceeded")
        _int(self.layout.packed_slots + self.layout.batch * total, 1, MAX_U64 + 1)

    def _source_range(self, rule):
        return (self.layout.n_exc, self.layout.n) if rule.source_inhibitory else (0, self.layout.n_exc)

    @property
    def offsets(self):
        offsets = [0]
        for rule in self.rules:
            first, end = self._source_range(rule)
            offsets.append(offsets[-1] + (end - first) * rule.fanout)
        return tuple(offsets)

    @property
    def edges(self):
        return self.offsets[-1]

    @property
    def first_id(self):
        # Keep *all* prior local batch-packed IDs numerically unchanged.
        return self.layout.packed_slots

    @property
    def stop_id(self):
        return self.first_id + self.layout.batch * self.edges

    @property
    def namespace(self):
        identity = {"version": VERSION, "local_namespace": self.layout.namespace.hex(),
                    "local_git_blob": LOCAL_BLOB, "rules": [asdict(r) for r in self.rules],
                    "address_rule": "after-all-local-batch-ids-plus-bridge-prefix-v1",
                    "target_sampling": "original-draw-full-destination-partial-fisher-yates-v1",
                    "base_weight": "original-draw-integer-times-1/16-fp32",
                    "delay": "fixed-rule-integral-step"}
        return sha256(_canonical(identity)).digest()

    def pack(self, batch, rule_index, pre, slot):
        _int(batch, 0, self.layout.batch - 1)
        _int(rule_index, 0, len(self.rules) - 1)
        r = self.rules[rule_index]
        first, end = self._source_range(r)
        _int(pre, first, end - 1)
        _int(slot, 0, r.fanout - 1)
        key = self.first_id + batch * self.edges + self.offsets[rule_index] + (pre-first) * r.fanout + slot
        return _int(key, self.first_id, self.stop_id - 1)

    def unpack(self, key):
        _int(key, self.first_id, self.stop_id - 1)
        batch, local = divmod(key - self.first_id, self.edges)
        offsets = self.offsets
        i = bisect_right(offsets, local) - 1
        r = self.rules[i]
        row, slot = divmod(local - offsets[i], r.fanout)
        first, end = self._source_range(r)
        pre = _int(first + row, first, end - 1)
        return batch, i, pre, slot


@dataclass(frozen=True)
class BridgeEdge:
    key: int
    batch: int
    rule: int
    source_block: int
    destination_block: int
    pre: int
    post: int
    inhibitory: bool
    delay: int
    base_bits: int


def _manifest(manifest):
    if type(manifest) is not BridgeManifest:
        raise ValueError("exact immutable bridge manifest required")
    manifest.__post_init__()
    return manifest


def _rule_fingerprint(manifest, i):
    return sha256(_canonical({"bridge_namespace": manifest.namespace.hex(),
                              "rule_index": i, "rule": asdict(manifest.rules[i])})).hexdigest()


def _bridge_records(manifest, keys, cap):
    _manifest(manifest)
    if type(keys) is not tuple or len(keys) > cap:
        raise ValueError("bounded bridge ID tuple required")
    decoded, requested = {}, {}
    for key in keys:
        batch, i, pre, slot = manifest.unpack(key)
        decoded[key] = (batch, i, pre, slot)
        requested.setdefault((i, pre), set()).add(slot)
    if sum(max(slots) + 1 for slots in requested.values()) > MAX_PREFIX_SLOTS:
        raise ValueError("bridge row prefix work exceeds bound")
    local = _local()
    generator = local._source()  # exact original v1 SHA256 bounded rejection primitive
    bases = {}
    for (i, pre), slots in sorted(requested.items()):
        rule = manifest.rules[i]
        fingerprint = _rule_fingerprint(manifest, i)
        swaps, seen = {}, set()
        n = manifest.layout.n  # full different destination population, no autapse exclusion
        for slot in range(max(slots) + 1):
            j = slot + _int(generator._draw(fingerprint, "bridge-target", pre, slot, n-slot), 0, n-slot-1)
            target = swaps.get(j, j)
            swaps[j] = swaps.get(slot, slot)
            swaps.pop(slot, None)
            if type(target) is not int or not 0 <= target < n or target in seen:
                raise ValueError("bridge sampling violated uniqueness/range")
            seen.add(target)
            if slot in slots:
                weight = 4 + _int(generator._draw(fingerprint, "bridge-base", pre, slot, 9), 0, 8)
                bases[(i, pre, slot)] = (target, local._base_bits(weight))
    output = {}
    for key, (batch, i, pre, slot) in decoded.items():
        r = manifest.rules[i]
        target, bits = bases[(i, pre, slot)]
        n = manifest.layout.n
        global_pre = r.source_block*n + pre
        global_post = r.destination_block*n + target
        if global_pre//n == global_post//n or global_pre == global_post:
            raise ValueError("bridge unexpectedly overlaps local topology")
        output[key] = BridgeEdge(key, batch, i, r.source_block, r.destination_block,
                                 global_pre, global_post, r.source_inhibitory, r.delay, bits)
    return output


def gather_bridge_edges(manifest, keys):
    records = _bridge_records(manifest, keys, MAX_REQUEST)
    return tuple(records[k] for k in keys)


def _keys(manifest, keys):
    if type(keys) is not tuple or len(keys) > MAX_REQUEST:
        raise ValueError("bounded combined ID tuple required")
    local, bridge = [], []
    for key in keys:
        _int(key, 0, manifest.stop_id - 1)
        if key < manifest.first_id:
            manifest.layout.unpack(key)
            local.append(key)
        else:
            manifest.unpack(key)
            bridge.append(key)
    return tuple(local), tuple(bridge)


@dataclass(frozen=True)
class BridgedWeightState:
    manifest: BridgeManifest
    local: object  # exact pinned previous BlockWeightOverlay; never rewritten
    bridge_overrides: tuple[tuple[int, int], ...] = ()
    _bound_namespace: bytes = field(init=False, repr=False, compare=False)

    def __post_init__(self):
        object.__setattr__(self, "_bound_namespace", _manifest(self.manifest).namespace)
        self._validate()

    @property
    def step(self):
        return self.local.step

    @classmethod
    def initial(cls, manifest):
        if cls is not BridgedWeightState:
            raise ValueError("exact bridged state class required")
        manifest = _manifest(manifest)
        return cls(manifest, _local().BlockWeightOverlay(manifest.layout))

    def _validate(self):
        manifest = _manifest(self.manifest)
        mod = _local()
        if manifest.namespace != self._bound_namespace:
            raise ValueError("bridge namespace changed")
        if (type(self.local) is not mod.BlockWeightOverlay or self.local.layout != manifest.layout
                or self.local.layout.namespace != manifest.layout.namespace):
            raise ValueError("local overlay does not match bridge manifest")
        self.local._validate()
        _int(self.step, 0, MAX_STEP)
        if type(self.bridge_overrides) is not tuple or len(self.bridge_overrides) > MAX_BRIDGE_OVERRIDES:
            raise ValueError("bridge override capacity exceeded")
        if self.step == 0 and self.bridge_overrides:
            raise ValueError("nonempty initial bridge overlay")
        # Necessary history-count bounds from the pinned write policies:
        # initial() has zero changed words, each apply advances once and
        # accepts at most MAX_REQUEST distinct records total. Reversion
        # cannot increase the changed-word count. Validate every entry
        # path, including direct construction and restored frames. This
        # does not authenticate individual writes or prove a full history.
        local_changed = len(self.local.overrides)
        if local_changed > self.step * mod.MAX_REQUEST:
            raise ValueError("local override count exceeds cumulative write budget")
        if local_changed + len(self.bridge_overrides) > self.step * MAX_REQUEST:
            raise ValueError("combined override count exceeds cumulative write budget")
        prev = -1
        keys = []
        for pair in self.bridge_overrides:
            if type(pair) is not tuple or len(pair) != 2:
                raise ValueError("invalid bridge override record")
            key, bits = pair
            manifest.unpack(key)
            mod._bits_valid(bits)
            if key <= prev:
                raise ValueError("bridge override keys must be strictly increasing")
            prev = key
            keys.append(key)
        base = _bridge_records(manifest, tuple(keys), MAX_BRIDGE_OVERRIDES)
        for key, bits in self.bridge_overrides:
            if base[key].inhibitory or bits == base[key].base_bits:
                raise ValueError("immutable inhibition or redundant bridge override")

    def apply(self, step, updates):
        self._validate()
        _int(step, 1, MAX_STEP)
        if step != self.step + 1:
            raise ValueError("bridged step must advance exactly once")
        if type(updates) is not tuple or len(updates) > MAX_REQUEST:
            raise ValueError("bounded combined update tuple required")
        mod = _local()
        seen, checked = set(), {}
        for item in updates:
            if type(item) is not tuple or len(item) != 2:
                raise ValueError("invalid combined update")
            key, bits = item
            _int(key, 0, self.manifest.stop_id - 1)
            mod._bits_valid(bits)
            if key in seen:
                raise ValueError("duplicate combined update ID")
            seen.add(key)
            checked[key] = bits
        local_keys, bridge_keys = _keys(self.manifest, tuple(checked))
        bridge_records = _bridge_records(self.manifest, bridge_keys, MAX_REQUEST)
        for key in bridge_keys:
            if bridge_records[key].inhibitory and checked[key] != bridge_records[key].base_bits:
                raise ValueError("immutable inhibitory bridge base")
        staged = dict(self.bridge_overrides)
        for key in bridge_keys:
            if checked[key] == bridge_records[key].base_bits:
                staged.pop(key, None)
            else:
                staged[key] = checked[key]
        if len(staged) > MAX_BRIDGE_OVERRIDES:
            raise ValueError("bridge override capacity exceeded")
        # Original local transaction is immutable and validates its own limits.
        # Joint publication occurs only when both complete candidate states pass.
        local_new = self.local.apply(step, tuple((k, checked[k]) for k in local_keys))
        return BridgedWeightState(self.manifest, local_new, tuple(sorted(staged.items())))

    def gather_bits(self, keys):
        self._validate()
        local_keys, bridge_keys = _keys(self.manifest, keys)
        local_values = dict(zip(local_keys, self.local.gather_bits(local_keys), strict=True))
        bridge = _bridge_records(self.manifest, bridge_keys, MAX_REQUEST)
        overrides = dict(self.bridge_overrides)
        return tuple(local_values[k] if k < self.manifest.first_id else overrides.get(k, bridge[k].base_bits)
                     for k in keys)

    def checkpoint(self):
        self._validate()
        local_bytes = self.local.checkpoint()  # exact prior frame unchanged
        payload = b"".join(RECORD.pack(key, bits) for key, bits in self.bridge_overrides)
        body = HEADER.pack(MAGIC, 1, self.manifest.namespace, self.step,
                           len(local_bytes), len(self.bridge_overrides)) + local_bytes + payload
        return body + sha256(body).digest()

    @classmethod
    def restore(cls, raw, expected_manifest, expected_step):
        if cls is not BridgedWeightState:
            raise ValueError("exact bridged state class required")
        manifest = _manifest(expected_manifest)
        _int(expected_step, 0, MAX_STEP)
        mod = _local()
        minimum = HEADER.size + mod.HEADER.size + mod.DIGEST_BYTES + DIGEST_BYTES
        maximum = HEADER.size + mod.MAX_FRAME_BYTES + RECORD.size * MAX_BRIDGE_OVERRIDES + DIGEST_BYTES
        if type(raw) is not bytes or not minimum <= len(raw) <= maximum:
            raise ValueError("invalid bounded combined frame size")
        magic, ver, namespace, step, local_len, n = HEADER.unpack_from(raw)
        if (magic != MAGIC or ver != 1 or namespace != manifest.namespace or step != expected_step
                or not mod.HEADER.size + mod.DIGEST_BYTES <= local_len <= mod.MAX_FRAME_BYTES
                or n > MAX_BRIDGE_OVERRIDES
                or len(raw) != HEADER.size + local_len + n * RECORD.size + DIGEST_BYTES):
            raise ValueError("combined checkpoint binding/length mismatch")
        if sha256(raw[:-DIGEST_BYTES]).digest() != raw[-DIGEST_BYTES:]:
            raise ValueError("combined checkpoint checksum mismatch")
        end = HEADER.size + local_len
        local = mod.BlockWeightOverlay.restore(raw[HEADER.size:end], manifest.layout, expected_step)
        records = tuple(RECORD.unpack_from(raw, end + i*RECORD.size) for i in range(n))
        result = cls(manifest, local, records)
        if result.checkpoint() != raw:
            raise ValueError("noncanonical combined checkpoint")
        return result
