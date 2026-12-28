"""Opt-in bounded exact FP32 AdEx neuron-field checkpoint experiment.

Packing/restoring an immutable representation only, not a numerical engine,
quantization, live resident-state or allocator-memory claim. No default change.
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path
import re
import struct
import sys
from typing import Mapping


_PIN = "52a5506477135a568e10d0d209d66cee5c010555"
_pinned = Path(__file__).with_name("adaptive_exact_field_storage.py").read_bytes()
if hashlib.sha1(b"blob " + str(len(_pinned)).encode("ascii") + b"\0" + _pinned).hexdigest() != _PIN:
    raise RuntimeError("pinned PackedField source changed")
from evaluation.adaptive_exact_field_storage import (  # noqa: E402
    Layout, PackedField, choose_mode, dense_cost, sparse_cost,
    MAX_CODEC_SLOTS, SPARSE, DENSE,
)

MAGIC = b"ADLNS001"
PREFIX = struct.Struct("<8sI")
SCHEMA = "experimental-neuron-fields-v1"
FIELD_NAMES = ("voltage_mV", "adaptation_pA")
SECTION = "heterogeneous_adex_runtime"
PACKED = "experimental_packed_neuron_fields_v1"
MAX_HEADER = 4096
MAX_WIRE = PREFIX.size + MAX_HEADER + 8 * MAX_CODEC_SLOTS + 32
MAX_FIXTURE_SECTION_BYTES = 16 * 1024**2


def _require(ok, reason):
    if not ok:
        raise ValueError(reason)


def _sha(raw):
    return hashlib.sha256(raw).hexdigest()


def _canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"),
                      ensure_ascii=True, allow_nan=False).encode("ascii")


def _nonnegative(value, name):
    _require(type(value) is int and 0 <= value <= (1 << 64) - 1, "invalid " + name)


def _finite_words(raw, count):
    _require(type(raw) is bytes and len(raw) == count * 4, "FP32 raw shape/length")
    for (word,) in struct.iter_unpack("<I", raw):
        _require(word & 0x7F800000 != 0x7F800000, "nonfinite FP32 word")


@dataclass(frozen=True)
class NeuronBinding:
    """Trusted expected metadata and initial CPU FP32 words for one batch row."""

    neuron_ids: tuple[str, ...]
    config_fingerprint: str
    batches: int
    page_neurons: int
    initial_voltage: bytes
    initial_adaptation: bytes

    def __post_init__(self):
        _require(type(self.neuron_ids) is tuple and len(self.neuron_ids) >= 1,
                 "ordered neuron identities must be nonempty tuple")
        _require(type(self.batches) is int and self.batches >= 1
                 and len(self.neuron_ids) * self.batches <= MAX_CODEC_SLOTS,
                 "neuron fixture allocation bound")
        _require(type(self.page_neurons) is int and 1 <= self.page_neurons <= MAX_CODEC_SLOTS,
                 "invalid page size")
        _require(all(type(i) is str and i.strip() and len(i.encode("utf-8")) <= 256
                     for i in self.neuron_ids) and len(set(self.neuron_ids)) == len(self.neuron_ids),
                 "invalid or duplicate ordered neuron ID")
        _require(type(self.config_fingerprint) is str
                 and re.fullmatch(r"[0-9a-f]{64}", self.config_fingerprint) is not None,
                 "invalid expected configuration fingerprint")
        _finite_words(self.initial_voltage, len(self.neuron_ids))
        _finite_words(self.initial_adaptation, len(self.neuron_ids))
        _require(self.initial_adaptation == b"\0" * (len(self.neuron_ids) * 4),
                 "expected actual initial positive-zero adaptation")
        # Preserve the original fixture cap and Layout's own shape constraints.
        self.layout

    @property
    def layout(self):
        return Layout(len(self.neuron_ids), 1, self.batches, self.page_neurons)

    def expected_header(self, step):
        _nonnegative(step, "logical_step")
        return {
            "schema": SCHEMA,
            "shape": [self.batches, len(self.neuron_ids)],
            "page_neurons": self.page_neurons,
            "dtype": "<f4",
            "logical_step": step,
            "config_fingerprint": self.config_fingerprint,
            "ordered_ids_sha256": _sha(_canonical(list(self.neuron_ids))),
            "initial_voltage_sha256": _sha(self.initial_voltage),
            "initial_adaptation_sha256": _sha(self.initial_adaptation),
            "packed_field_git_blob": _PIN,
        }

    def initial_word(self, name, slot):
        _require(name in FIELD_NAMES and type(slot) is int and 0 <= slot < self.layout.slots,
                 "field or slot outside expected binding")
        data = self.initial_voltage if name == FIELD_NAMES[0] else self.initial_adaptation
        # Stable row-major batch/neuron positions; no arithmetic conversion.
        k = (slot % len(self.neuron_ids)) * 4
        return data[k:k+4]


def _baseline(binding, name):
    # Precompute immutable callback inputs so PackedField does not reconstruct
    # Layout for each word. Same exact row-major mapping.
    n = len(binding.neuron_ids)
    data = binding.initial_voltage if name == FIELD_NAMES[0] else binding.initial_adaptation
    def word(slot):
        k = (slot % n) * 4
        return data[k:k+4]
    return word


def _values(raw):
    return (raw[i:i+4] for i in range(0, len(raw), 4))


def _field_bytes(layout, count, mode):
    return sparse_cost(layout, count, 4) if mode == SPARSE else dense_cost(layout, 4)


def _reserve(binding, payload_lengths, cap):
    _nonnegative(cap, "packed coexistence reservation")
    # Reference assembly/restore coexistence reservation, not OS peak:
    # source + independently restored raw fields, retained baseline one row,
    # representation payloads plus an independent complete framed wire copy.
    payload = sum(payload_lengths)
    needed = (16 * binding.layout.slots + len(binding.initial_voltage)
              + len(binding.initial_adaptation) + 2 * payload
              + PREFIX.size + MAX_HEADER + 32)
    _require(needed <= cap, "packed coexistence reservation refused")
    return needed


def _wire(header, payloads):
    h = _canonical(header)
    _require(0 < len(h) <= MAX_HEADER, "header allocation bound")
    body = PREFIX.pack(MAGIC, len(h)) + h + b"".join(payloads)
    return body + hashlib.sha256(body).digest()


def pack_pair(binding, *, logical_step, voltage_mV, adaptation_pA, packed_coexistence_cap):
    """Return complete versioned bytes and logical cost, no source mutation."""
    _require(type(binding) is NeuronBinding, "expected validated binding")
    header = binding.expected_header(logical_step)
    layout = binding.layout
    given = (voltage_mV, adaptation_pA)
    plans = []
    for name, raw in zip(FIELD_NAMES, given, strict=True):
        _finite_words(raw, layout.slots)
        baseline = _baseline(binding, name)
        count = sum(v != baseline(i) for i, v in enumerate(_values(raw)))
        mode = choose_mode(layout, count, 4)
        plans.append((name, raw, baseline, count, mode, _field_bytes(layout, count, mode)))
    needed = _reserve(binding, [plan[-1] for plan in plans], packed_coexistence_cap)
    descriptions, payloads = [], []
    for name, raw, baseline, count, mode, length in plans:
        field = PackedField.from_values(layout, 4, baseline, _values(raw), mode)
        _require(field.count == count and len(field.payload) == length, "PackedField size/count changed")
        _require(b"".join(field.values()) == raw, "PackedField changed FP32 words")
        descriptions.append({"name": name, "mode": mode, "count": count,
                             "bytes": length, "sha256": _sha(field.payload)})
        payloads.append(field.payload)
    header["fields"] = descriptions
    wire = _wire(header, payloads)
    return wire, {"fields": descriptions, "wire_bytes": len(wire),
                  "dense_neuron_bytes": sum(map(len, given)),
                  "packed_payload_bytes": sum(map(len, payloads)),
                  "packed_coexistence_reservation_bytes": needed}


def unpack_pair(wire, binding, *, expected_logical_step, packed_coexistence_cap):
    """Independently restore exact bytes after fail-closed shape/time/config checks."""
    _require(type(binding) is NeuronBinding, "expected validated binding")
    _require(type(wire) is bytes and PREFIX.size + 32 < len(wire) <= MAX_WIRE, "wire size bound")
    body, checksum = wire[:-32], wire[-32:]
    _require(hashlib.sha256(body).digest() == checksum, "wire checksum mismatch")
    magic, n = PREFIX.unpack(body[:PREFIX.size])
    _require(magic == MAGIC and 0 < n <= MAX_HEADER
             and PREFIX.size + n <= len(body), "wire schema/header length")
    h = body[PREFIX.size:PREFIX.size + n]
    try:
        header = json.loads(h.decode("ascii"))
        _require(type(header) is dict and _canonical(header) == h, "noncanonical header")
    except (UnicodeError, json.JSONDecodeError, TypeError, ValueError) as exc:
        raise ValueError("invalid canonical header") from exc
    expected = binding.expected_header(expected_logical_step)
    _require(set(header) == set(expected) | {"fields"}
             and all(_canonical(header[k]) == _canonical(v) for k, v in expected.items()),
             "wrong expected identity/configuration/step/baseline/shape")
    fields = header["fields"]
    _require(type(fields) is list and len(fields) == len(FIELD_NAMES), "field membership")
    layout = binding.layout
    lengths = []
    for f, name in zip(fields, FIELD_NAMES, strict=True):
        _require(type(f) is dict and set(f) == {"name", "mode", "count", "bytes", "sha256"}
                 and f["name"] == name, "field descriptor identity")
        mode, count = f["mode"], f["count"]
        _require(type(mode) is int and mode in (SPARSE, DENSE)
                 and type(count) is int and 0 <= count <= layout.slots
                 and type(f["bytes"]) is int and f["bytes"] == _field_bytes(layout, count, mode)
                 and mode == choose_mode(layout, count, 4)
                 and type(f["sha256"]) is str and re.fullmatch(r"[0-9a-f]{64}", f["sha256"]) is not None,
                 "noncanonical field mode/count/length/digest")
        lengths.append(f["bytes"])
    _require(len(body) == PREFIX.size+n+sum(lengths), "payload length/trailing bytes")
    _reserve(binding, lengths, packed_coexistence_cap)
    restored = {}
    offset = PREFIX.size+n
    for f in fields:
        name, mode, count, length = f["name"], f["mode"], f["count"], f["bytes"]
        payload = body[offset:offset+length]
        _require(_sha(payload) == f["sha256"], "field digest mismatch")
        baseline = _baseline(binding, name)
        field = PackedField(layout, 4, baseline, mode, count, payload)
        raw = b"".join(field.values())
        _finite_words(raw, layout.slots)
        _require(sum(v != baseline(i) for i, v in enumerate(_values(raw))) == count,
                 "reconstructed field occupancy mismatch")
        restored[name] = raw
        offset += length
    return restored


# Optional actual checkpoint adapter. No torch import unless explicitly used.
# This path is intended for later exact small CPU tests; never auto-installed.
def _torch_cpu_raw(t, shape, torch):
    _require(sys.byteorder == "little" and torch.is_tensor(t)
             and t.device.type == "cpu" and t.dtype == torch.float32
             and t.layout == torch.strided and tuple(t.shape) == tuple(shape),
             "only exact CPU FP32 neuron tensors supported in this prototype")
    return bytes(t.detach().contiguous().view(torch.uint8).reshape(-1).tolist())


def binding_from_actual_configuration(configuration, *, dt_ms, substeps, batches, page_neurons=4096):
    import torch
    from core.heterogeneous_adex import HeterogeneousAdExNeuron
    # Check known fixture bounds before actual initial-state allocation.
    n = len(configuration.neuron_ids)
    _require(type(batches) is int and 1 <= batches and 1 <= n
             and batches*n <= MAX_CODEC_SLOTS, "neuron fixture allocation bound")
    initial = HeterogeneousAdExNeuron(configuration).initial_state(1, device="cpu", dtype=torch.float32)
    return NeuronBinding(tuple(configuration.neuron_ids),
                         configuration.fingerprint(dt_ms=dt_ms, substeps=substeps),
                         batches, page_neurons,
                         _torch_cpu_raw(initial.voltage_mV, (1,n), torch),
                         _torch_cpu_raw(initial.adaptation_pA, (1,n), torch))


def _validate_sections(sections, binding, step, *, packed):
    _nonnegative(step, "logical_step")
    _require(type(binding) is NeuronBinding and isinstance(sections, Mapping)
             and SECTION in sections and isinstance(sections[SECTION], Mapping),
             "missing canonical neuron section")
    node = sections[SECTION]
    _require(type(node.get("schema_version")) is int and node["schema_version"] == 1
             and type(node.get("logical_step")) is int and node["logical_step"] == step
             and type(node.get("config_fingerprint")) is str
             and node["config_fingerprint"] == binding.config_fingerprint
             and type(node.get("neuron_ids")) in (tuple, list)
             and all(type(i) is str for i in node["neuron_ids"])
             and tuple(node["neuron_ids"]) == binding.neuron_ids,
             "canonical section metadata mismatch")
    _require((PACKED in node and all(name not in node for name in FIELD_NAMES)) if packed
             else (PACKED not in node and all(name in node for name in FIELD_NAMES)),
             "missing or duplicate representations")
    return node


def _copy_tree(tree, torch):
    # Bound total copied tensor bytes in the small prototype before copying;
    # reject unrecognized objects and cycles, preserve existing nested values.
    budget = [0]
    nodes = [0]
    seen = set()
    def check(x, depth=0):
        nodes[0] += 1
        _require(depth <= 64 and nodes[0] <= 100000, "small section depth/node bound")
        if torch.is_tensor(x):
            _require(x.device.type == "cpu" and x.layout == torch.strided, "small CPU tensor-only checkpoint")
            budget[0] += x.numel()*x.element_size()
            _require(budget[0] <= MAX_FIXTURE_SECTION_BYTES, "small section byte bound")
        elif isinstance(x, Mapping) or type(x) in (tuple, list):
            ident = id(x)
            _require(ident not in seen, "cyclic checkpoint container")
            seen.add(ident)
            if isinstance(x, Mapping):
                _require(all(isinstance(k,str) for k in x), "nonstring section key")
                for k,y in x.items():
                    budget[0] += len(k.encode("utf-8"))
                    _require(budget[0] <= MAX_FIXTURE_SECTION_BYTES, "small section byte bound")
                    check(y, depth+1)
            else:
                for y in x: check(y, depth+1)
            seen.remove(ident)
        elif type(x) is str:
            budget[0] += len(x.encode("utf-8"))
            _require(budget[0] <= MAX_FIXTURE_SECTION_BYTES, "small section byte bound")
        elif type(x) is float:
            _require(math.isfinite(x), "nonfinite section scalar")
        elif x is None or type(x) in (bool, int):
            pass
        else:
            raise ValueError("unsupported checkpoint value")
    def copy(x):
        if torch.is_tensor(x):
            return x.detach().clone()
        if isinstance(x, Mapping):
            return {k:copy(v) for k,v in x.items()}
        if type(x) is tuple:
            return tuple(copy(v) for v in x)
        if type(x) is list:
            return [copy(v) for v in x]
        return x
    check(tree)
    return copy(tree)


def pack_sections(sections, binding, *, expected_logical_step, packed_coexistence_cap):
    """Wrap exactly two original neuron tensors; all other sections copied."""
    import torch
    node = _validate_sections(sections, binding, expected_logical_step, packed=False)
    shape = (binding.batches, len(binding.neuron_ids))
    raw = {name:_torch_cpu_raw(node[name],shape,torch) for name in FIELD_NAMES}
    wire, stats = pack_pair(binding, logical_step=expected_logical_step,
                            packed_coexistence_cap=packed_coexistence_cap, **raw)
    out = _copy_tree(sections, torch)
    for name in FIELD_NAMES:
        del out[SECTION][name]
    # BrainStateSnapshot accepts tensors/primitive structures, not bare bytes.
    out[SECTION][PACKED] = torch.tensor(list(wire), dtype=torch.uint8)
    return out, stats


def unpack_sections(sections, binding, *, expected_logical_step, packed_coexistence_cap):
    """Reconstruct original canonical fields, then caller uses original restore."""
    import torch
    _require(sys.byteorder == "little", "unverified host byte order")
    node = _validate_sections(sections, binding, expected_logical_step, packed=True)
    payload = node[PACKED]
    _require(torch.is_tensor(payload) and payload.device.type == "cpu"
             and payload.dtype == torch.uint8 and payload.layout == torch.strided
             and payload.ndim == 1 and payload.numel() <= MAX_WIRE,
             "invalid packed section tensor")
    raw = unpack_pair(bytes(payload.detach().contiguous().tolist()), binding,
                      expected_logical_step=expected_logical_step,
                      packed_coexistence_cap=packed_coexistence_cap)
    out = _copy_tree(sections, torch)
    del out[SECTION][PACKED]
    for name in FIELD_NAMES:
        out[SECTION][name] = torch.frombuffer(bytearray(raw[name]), dtype=torch.float32).clone().reshape(
            binding.batches, len(binding.neuron_ids))
    return out
