"""Explicit manufactured replay comparison: no live routing or action authority."""
from dataclasses import dataclass
import hashlib
import json
import math

import torch
from core.dynamics.heterogeneous_adex_circuit import HeterogeneousCircuitConfiguration

from perception.spiking_thalamic_gate import FixedSpikingThalamicGate, SpikingGateState
from perception.thalamus_gate import ThalamusAttentionGate


@dataclass(frozen=True)
class Observation:
    source: str
    sequence: int
    timestamp_ns: int
    encoder_id: str
    encoder_version: str


@dataclass(frozen=True, eq=False)
class ReplaySnapshot:
    embeddings: tuple[torch.Tensor | None, ...]
    observations: tuple[Observation | None, ...]
    contract_sha256: str


@dataclass(frozen=True, eq=False)
class FixedReplaySpec:
    configuration: HeterogeneousCircuitConfiguration
    synthetic_source_sha256: str
    window_steps: int
    current_offset_pA: float
    current_gain_pA: float


@dataclass(frozen=True, eq=False)
class ShadowContinuation:
    session_id: str
    binding_sha256: str
    latest: tuple[Observation | None, ...]
    native: SpikingGateState
    native_sha256: str
    lineage_sha256: str


@dataclass(frozen=True)
class ShadowReceipt:
    status: str
    session_id: str
    binding_sha256: str
    contract_sha256: str
    observation_sha256: str
    valid: tuple[bool, ...]
    dt_ms: float
    substeps: int
    window_steps: int
    start_steps: tuple[int, ...]
    end_steps: tuple[int, ...]
    rates_hz: tuple[float, ...]
    ann_weights: tuple[float, ...] | None
    fixed_internal_ann_weights: tuple[float, ...] | None
    snn_weights: tuple[float, ...] | None
    fused_l2: float | None


def _hash(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def _sha(value):
    if type(value) is not str or len(value) != 64 or any(c not in "0123456789abcdef" for c in value):
        raise ValueError("expected lowercase sha256 provenance")
    return value


def _label(value):
    if type(value) is not str or not value.strip() or len(value) > 128:
        raise ValueError("invalid bounded identity")
    return value


def _observation(value):
    if type(value) is not Observation:
        raise ValueError("explicit observation metadata required")
    a = (_label(value.source), value.sequence, value.timestamp_ns, _label(value.encoder_id), _label(value.encoder_version))
    if any(type(x) is not int or not 0 <= x < 2**63 for x in a[1:3]):
        raise ValueError("invalid sequence or capture timestamp_ns")
    return a


def _lineage(binding, latest, native_sha):
    # Integrity check for caller-owned replay data, not authentication.
    return _hash([binding, [None if item is None else _observation(item) for item in latest], _sha(native_sha)])


def _precision_binding():
    try:
        autocast = torch.is_autocast_enabled("cpu")
    except TypeError:
        autocast = torch.is_autocast_cpu_enabled()
    if autocast or torch.get_default_device().type != "cpu":
        raise ValueError("CPU replay refuses autocast or non-CPU default device")
    b = torch.backends
    if hasattr(b, "fp32_precision"):
        modes = [("global", b.fp32_precision)]
        if b.mkldnn.is_available():
            modes.append(("mkldnn", b.mkldnn.fp32_precision))
            for op in ("matmul", "conv", "rnn"):
                modes.append((op, getattr(b.mkldnn, op).fp32_precision))
        if any(mode not in ("ieee", "none") for _, mode in modes):
            raise ValueError("CPU replay refuses reduced FP32 precision")
    else:
        modes = [("legacy_matmul", torch.get_float32_matmul_precision())]
        if modes[0][1] != "highest":
            raise ValueError("CPU replay refuses reduced FP32 precision")
    return (tuple(modes), bool(b.mkldnn.enabled), torch.get_num_threads(), torch.get_num_interop_threads())


def _bytes(tensor):
    return bytes(tensor.detach().contiguous().reshape(-1).view(torch.uint8).tolist())


def _unhooked_ann(thalamus):
    # Declared plain-module comparator, not an adversarial Python sandbox.
    for m in thalamus.modules():
        if ("forward" in vars(m) or m._forward_pre_hooks or m._forward_hooks):
            raise ValueError("replay refuses modified forward or instance forward hooks")
    module_api = torch.nn.modules.module
    for name in ("_global_forward_pre_hooks", "_global_forward_hooks", "_global_parameter_registration_hooks", "_global_module_registration_hooks", "_global_buffer_registration_hooks"):
        if getattr(module_api, name, None):
            raise ValueError("replay refuses global module hooks")


def _frozen_ann(thalamus):
    if type(thalamus) is not ThalamusAttentionGate or any(m.training for m in thalamus.modules()):
        raise ValueError("exact eval-mode ANN gate required")
    _unhooked_ann(thalamus)
    children = (thalamus.screen_proj, thalamus.camera_proj, thalamus.audio_proj, thalamus.spotlight_gate)
    if any(type(m) is not torch.nn.Linear for m in children):
        raise ValueError("exact linear projection required")
    hidden = children[0].in_features
    if not 1 <= hidden <= 64:
        raise ValueError("manufactured replay width exceeds bound")
    if (any((m.in_features, m.out_features) != (hidden, hidden) for m in children[:3])
            or (children[3].in_features, children[3].out_features) != (3 * hidden, 3)):
        raise ValueError("unexpected ANN projection shape")
    params = list(thalamus.named_parameters())
    dtype = params[0][1].dtype
    if dtype not in (torch.float32, torch.float64):
        raise ValueError("CPU FP32/FP64 only")
    if any(p.device.type != "cpu" or p.dtype != dtype or not bool(torch.isfinite(p).all()) for _,p in params):
        raise ValueError("finite CPU parameters of exact common dtype required")
    copied = {name: p.detach().clone() for name,p in params}
    digests = [(name, str(p.dtype), tuple(p.shape), hashlib.sha256(_bytes(p)).hexdigest()) for name,p in sorted(copied.items())]
    # Meta construction and to_empty avoid consuming caller RNG.
    with torch.device("meta"):
        ann = ThalamusAttentionGate(hidden).to(dtype=dtype)
    ann = ann.to_empty(device="cpu").eval()
    ann.load_state_dict(copied, strict=True)
    return ann, hidden, dtype, _hash(digests)


def _record(gate, native):
    sections = gate.to_sections(native)
    if len(sections) != 1:
        raise ValueError("unexpected fixed gate section contract")
    record = next(iter(sections.values()))
    return record["payload"]["manifest"], _sha(record["sha256"])


def _tuple(t):
    if t is None:
        return None
    values = tuple(float(v) for v in t.reshape(-1).tolist())
    if len(values) != 3 or not all(math.isfinite(v) for v in values):
        raise ValueError("invalid gate aggregate")
    return values


@torch.no_grad()
def compare_thalamic_shadow(snapshot, thalamus, spec, *, shadow_session_id, prior_shadow=None):
    """Caller explicitly replays manufactured inputs; only isolated state returns.

    Capture timestamp_ns is not an integration clock. A missing lane pauses its
    own logical ticks. ANN absent placeholders are numeric mask implementation,
    not observations. No fallback, action, publication or session commit.
    The caller supplies a pristine fixed specification, not a prepared gate.
    Trusted serial execution only; no mutation or Python monkeypatching.
    """
    return _compare_thalamic_shadow(snapshot, thalamus, spec, shadow_session_id=shadow_session_id,
                                    prior_shadow=prior_shadow)


@torch.no_grad()
def _compare_thalamic_shadow(snapshot, thalamus, spec, *, shadow_session_id,
                             prior_shadow=None, fixture=None):
    if (type(snapshot) is not ReplaySnapshot or type(spec) is not FixedReplaySpec
            or type(spec.configuration) is not HeterogeneousCircuitConfiguration):
        raise ValueError("explicit replay snapshot and pristine fixed specification required")
    sid = _label(shadow_session_id)
    if not sid.startswith("shadow:") or len(sid) <= 7:
        raise ValueError("explicit separate shadow session required")
    contract = _sha(snapshot.contract_sha256)
    if type(snapshot.embeddings) is not tuple or type(snapshot.observations) is not tuple or len(snapshot.embeddings) != 3 or len(snapshot.observations) != 3:
        raise ValueError("three exact positional lanes required")
    precision = _precision_binding()
    ann, hidden, dtype, param_sha = _frozen_ann(thalamus)
    gate = FixedSpikingThalamicGate(
        spec.configuration, synthetic_source_sha256=_sha(spec.synthetic_source_sha256),
        window_steps=spec.window_steps, current_offset_pA=spec.current_offset_pA,
        current_gain_pA=spec.current_gain_pA,
    )
    fresh = gate.initial_state(sid)
    manifest, _ = _record(gate, fresh)
    if manifest["purpose"] != "manufactured_input_fixed_gate":
        raise ValueError("manufactured fixed gate required")
    binding_data = [sid, contract, param_sha, manifest, fresh.binding_fingerprint, precision]
    if fixture is not None:
        binding_data.append(fixture[0])
    binding = _hash(binding_data)
    if prior_shadow is None:
        native = fresh
        latest = (None, None, None)
    else:
        if (type(prior_shadow) is not ShadowContinuation or prior_shadow.session_id != sid
                or prior_shadow.binding_sha256 != binding or type(prior_shadow.native) is not SpikingGateState
                or prior_shadow.native.session_id != sid or type(prior_shadow.latest) is not tuple or len(prior_shadow.latest) != 3):
            raise ValueError("shadow session or binding mismatch")
        _, old_digest = _record(gate, prior_shadow.native)
        if (old_digest != prior_shadow.native_sha256
                or prior_shadow.lineage_sha256 != _lineage(binding, prior_shadow.latest, old_digest)):
            raise ValueError("shadow native state or lineage changed")
        native, latest = prior_shadow.native, prior_shadow.latest
    valid, inputs, observations = [], [], []
    next_latest = [None if value is None else Observation(*_observation(value)) for value in latest]
    for i, (tensor, meta) in enumerate(zip(snapshot.embeddings, snapshot.observations)):
        if latest[i] is not None:
            _observation(latest[i])
        if tensor is None and meta is None:
            valid.append(False); inputs.append(None); observations.append(None)
            continue
        values = _observation(meta)
        if (type(tensor) is not torch.Tensor or tensor.shape != (1, hidden)
                or tensor.device.type != "cpu" or tensor.dtype != dtype or tensor.layout != torch.strided
                or tensor.requires_grad or not bool(torch.isfinite(tensor).all())):
            raise ValueError("invalid observed replay embedding")
        old = latest[i]
        if old is not None and ((old.source, old.encoder_id, old.encoder_version) != (meta.source, meta.encoder_id, meta.encoder_version)
                or meta.sequence <= old.sequence or meta.timestamp_ns <= old.timestamp_ns):
            raise ValueError("changed source or stale/repeated replay observation")
        copied = tensor.detach().clone().contiguous()
        valid.append(True); inputs.append(copied)
        observations.append((values, hashlib.sha256(_bytes(copied)).hexdigest()))
        next_latest[i] = Observation(*values)
    mask = torch.tensor([valid], dtype=torch.bool, device="cpu")
    start = native.logical_steps
    if any(valid):
        baseline_inputs = tuple(x if x is not None else torch.zeros((1, hidden), dtype=dtype, device="cpu") for x in inputs)
        ann_fused, ann_w, _ = ann(*baseline_inputs, modality_mask=mask)
        if not bool(torch.isfinite(ann_fused).all()) or not bool(torch.isfinite(ann_w).all()):
            raise ValueError("nonfinite deployed ANN comparator")
    else:
        ann_fused = ann_w = None
    if fixture is None:
        result = gate.advance(ann, tuple(inputs), mask, session_id=sid, initial_state=native)
    else:
        result, applied = gate._advance(ann, tuple(inputs), mask, session_id=sid,
                                       initial_state=native, fixture_left_pA=fixture[1],
                                       fixture_receipt=True)
    end = result.final_state.logical_steps
    if end != tuple(t + (manifest["window_steps"] if v else 0) for t,v in zip(start, valid)):
        raise ValueError("unexpected shadow clock")
    if result.status not in ("READY", "NO_VALID_MODALITY", "NO_SPIKE_RATE"):
        raise ValueError("unexpected shadow status")
    delta = float(torch.linalg.vector_norm(ann_fused - result.fused)) if result.status == "READY" else None
    if delta is not None and not math.isfinite(delta):
        raise ValueError("nonfinite fusion difference")
    _, digest = _record(gate, result.final_state)
    if _precision_binding() != precision:
        raise ValueError("replay precision or thread settings changed during comparison")
    receipt = ShadowReceipt(result.status, sid, binding, contract, _hash(observations), tuple(valid), float(manifest["dt_ms"]), manifest["substeps"], manifest["window_steps"], start, end, _tuple(result.rates_hz), _tuple(ann_w), _tuple(result.baseline_weights), _tuple(result.weights), delta)
    next_latest = tuple(next_latest)
    continuation = ShadowContinuation(sid, binding, next_latest, result.final_state, digest, _lineage(binding, next_latest, digest))
    return (receipt, continuation) if fixture is None else (receipt, continuation, applied)
