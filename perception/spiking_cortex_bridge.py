"""Bounded offline fixed-SNN to existing ANN cortex; no policy/action path."""
from dataclasses import dataclass, field
import hashlib
import math

import torch

from core.state.neural_state import (
    AstrocyteState, CortexState, HippocampalMemoryState, RouterState,
)
from perception.contracts import SensorModality
from perception.sensory_agent import SensoryAgentCoordinator
from perception.sensory_cortex import (
    EncodedSensorySignal, EncoderDescriptor, SensoryCortex, SpatialReference,
)
from perception.spiking_thalamic_gate import (
    FixedSpikingThalamicGate, SpikingGateResult, SpikingGateState,
)


@dataclass(frozen=True, eq=False)
class SpikingCortexContinuation:
    """In-memory, caller-owned state; not a runtime persistence section."""

    session_id: str
    gate_state: SpikingGateState
    previous_fusion: torch.Tensor | None
    ssm_state: tuple | None
    cortex_state: CortexState | None
    binding_digest: str
    _owners: tuple = field(repr=False)


@dataclass(frozen=True, eq=False)
class SpikingCortexResult:
    gate: SpikingGateResult
    cortical_output: torch.Tensor | None
    field_output: torch.Tensor | None
    surprise: float | None
    continuation: SpikingCortexContinuation


def _vector(value, shape):
    if (type(value) is not torch.Tensor or value.device.type != "cpu"
            or value.dtype != torch.float32 or value.layout != torch.strided
            or tuple(value.shape) != shape or value.requires_grad
            or not bool(torch.isfinite(value).all())):
        raise ValueError("expected finite detached CPU FP32 tensor of exact shape")
    return value.detach().clone().contiguous()


def _execution_precision():
    """Read the CPU precision contract; do not change process-wide settings."""
    try:
        cpu_autocast = torch.is_autocast_enabled("cpu")
    except TypeError:  # PyTorch versions before the device-aware query.
        cpu_autocast = torch.is_autocast_cpu_enabled()
    if (cpu_autocast or torch.get_default_dtype() != torch.float32
            or torch.get_default_device().type != "cpu"):
        raise ValueError("fixed cortex requires CPU FP32 defaults and CPU autocast disabled")

    # Do not mix the legacy matmul query with the newer per-backend API.
    # New API 'none' means no reduced-precision override at that level;
    # check every relevant ancestor as well as the CPU operator settings.
    backends = torch.backends
    if hasattr(backends, "fp32_precision"):
        modes = [("global", backends.fp32_precision)]
        if backends.mkldnn.is_available():
            modes.append(("mkldnn", backends.mkldnn.fp32_precision))
            for operator in ("matmul", "conv", "rnn"):
                modes.append((operator, getattr(backends.mkldnn, operator).fp32_precision))
        if any(mode not in ("ieee", "none") for _, mode in modes):
            raise ValueError("fixed cortex refuses reduced FP32 execution precision")
    else:
        mode = torch.get_float32_matmul_precision()
        if mode != "highest":
            raise ValueError("fixed cortex refuses reduced FP32 execution precision")
        modes = [("legacy_matmul", mode)]
    return tuple(modes), bool(backends.mkldnn.enabled)


@dataclass(frozen=True)
class _EncoderContract:
    modality: str
    encoder_id: str
    version: str
    output_dim: int
    output_kind: str
    normalized: bool
    temporal_stride_ns: int | None
    coordinate_frame: tuple | None
    unit: str | None


def _contract_text(value, *, optional=False):
    if optional and value is None:
        return None
    if type(value) is not str or not value.strip() or len(value) > 512:
        raise ValueError("invalid or out-of-bounds encoder contract text")
    return value


def _descriptor_contract(descriptor, modality):
    """Copy declared configuration into immutable primitive values, not aliases."""
    if (type(descriptor) is not EncoderDescriptor or descriptor.modality is not modality
            or type(descriptor.output_dim) is not int or not 1 <= descriptor.output_dim <= 4096
            or type(descriptor.output_kind) is not str or descriptor.output_kind != "vector"
            or type(descriptor.normalized) is not bool):
        raise ValueError("invalid or out-of-bounds active encoder descriptor")
    stride = descriptor.temporal_stride_ns
    if stride is not None and (type(stride) is not int or not 1 <= stride < (1 << 63)):
        raise ValueError("invalid encoder stride")
    frame = descriptor.coordinate_frame
    if frame is not None:
        if (type(frame) is not SpatialReference or type(frame.axes) is not tuple
                or not 1 <= len(frame.axes) <= 16):
            raise ValueError("invalid encoder coordinate frame")
        axes = tuple(_contract_text(axis) for axis in frame.axes)
        handedness = _contract_text(frame.handedness)
        if len(set(axes)) != len(axes) or handedness not in ("left", "right", "not_applicable"):
            raise ValueError("invalid encoder coordinate axes or handedness")
        frame = (_contract_text(frame.frame_id), axes, _contract_text(frame.unit), handedness)
    return _EncoderContract(
        modality.value, _contract_text(descriptor.encoder_id), _contract_text(descriptor.version),
        descriptor.output_dim, descriptor.output_kind, descriptor.normalized, stride,
        frame, _contract_text(descriptor.unit, optional=True),
    )


def _encoder_binding(coordinator):
    """Bind all supported channel registrations, including currently absent ones.

    The existing exact SensoryCortex owns the live registration map. This
    offline path never calls encode(), so only its *declared* versioned output
    contract is meaningful here; arbitrary encoder internals are not hashed.
    """
    stream = coordinator.stream_runtime
    cortex = stream.cortex
    if type(cortex) is not SensoryCortex or type(cortex._encoders) is not dict:
        raise TypeError("fixed cortex requires an exact SensoryCortex registry")
    channels = {
        SensorModality.SCREEN: 0, SensorModality.CAMERA: 1,
        SensorModality.MICROPHONE: 2, SensorModality.SYSTEM_AUDIO: 2,
    }
    if coordinator._CHANNELS != channels:
        raise ValueError("unexpected fixed channel map")
    expected = {modality.value for modality in channels}
    if not set(coordinator.projections.keys()).issubset(expected):
        raise ValueError("unsupported fixed cortex projection")
    owners = [stream, cortex]
    records = {}
    for modality in sorted(channels, key=lambda item: item.value):
        encoder = cortex._encoders.get(modality)
        projection = (coordinator.projections[modality.value]
                      if modality.value in coordinator.projections else None)
        if (encoder is None) != (projection is None):
            raise ValueError("active encoder registration differs from fixed projections")
        owners.extend((encoder, projection))
        if encoder is None:
            records[modality] = None
            continue
        contract = _descriptor_contract(encoder.descriptor, modality)
        if (type(projection) is not torch.nn.Linear or projection.in_features != contract.output_dim
                or projection.out_features != coordinator.hidden_dim):
            raise ValueError("encoder contract differs from fixed projection shape")
        records[modality] = contract
    return records, tuple(owners)


def _same_owners(a, b):
    return len(a) == len(b) and all(x is y for x, y in zip(a, b))


def _binding(agent, coordinator):
    """Detect changes to the selected small tensor state and scalar settings.

    Same-object ownership and stable caller configuration are additionally
    required. This digest is not a checkpoint or an authentication boundary.
    """
    precision = _execution_precision()
    encoders, registry_owners = _encoder_binding(coordinator)
    modules = {
        "thalamus": agent.thalamus, "ssm": agent.oscillatory_ssm,
        "modulator": agent.modulator, "cortex": agent.cortex,
        "volume": agent.volume_field, "projections": coordinator.projections,
    }
    tensors = [(name + "." + key, value)
               for name, module in modules.items()
               for key, value in module.state_dict().items()]
    if sum(value.numel() for _, value in tensors) > 500_000:
        raise ValueError("fixed spiking cortical entrypoint tensor budget exceeded")
    c = agent.cortex
    settings = (
        precision, tuple(encoders.items()),
        agent.oscillatory_ssm.hidden_dim, agent.oscillatory_ssm.theta_period,
        c.hidden_dim, c.astrocyte.hidden_dim, c.astrocyte.decay,
        c.hippocampus.hidden_dim, c.hippocampus.lr, c.hippocampus.decay,
        *(value for router in (c.left_router, c.right_router)
          for value in (router.num_experts, router.top_k, router.fatigue_decay)),
        *(expert.use_ternary for experts in (c.left_experts, c.right_experts)
          for expert in experts),
        agent.volume_field.diffuser.stride, agent.volume_field.diffuser.padding,
        agent.volume_field.diffuser.dilation, agent.volume_field.diffuser.groups,
        agent.volume_field.diffuser.padding_mode,
    )
    digest = hashlib.sha256(repr(settings).encode("utf-8"))
    for name, value in sorted(tensors, key=lambda pair: pair[0]):
        if (type(value) is not torch.Tensor or value.device.type != "cpu"
                or value.dtype != torch.float32 or value.layout != torch.strided
                or not bool(torch.isfinite(value).all())):
            raise ValueError("selected bridge module state must be finite CPU FP32")
        raw = bytes(value.detach().contiguous().reshape(-1).view(torch.uint8).tolist())
        header = repr((name, tuple(value.shape), len(raw))).encode("utf-8")
        digest.update(len(header).to_bytes(4, "little"))
        digest.update(header)
        digest.update(raw)
    return digest.hexdigest(), (*modules.values(), *registry_owners), encoders


def _copy_ann(agent, fusion, ssm, cortex, hidden):
    if fusion is None and ssm is None and cortex is None:
        return None, None, None
    fusion = _vector(fusion, (1, hidden))
    if (type(ssm) is not tuple or len(ssm) != 3 or type(ssm[2]) is not int
            or not 1 <= ssm[2] < (1 << 63) - 1):
        raise ValueError("invalid SSM continuation")
    ssm = (_vector(ssm[0], (1, hidden)), _vector(ssm[1], (1, hidden)), ssm[2])
    if (type(cortex) is not CortexState or type(cortex.left_router) is not RouterState
            or type(cortex.right_router) is not RouterState
            or type(cortex.astrocyte) is not AstrocyteState
            or type(cortex.hippocampus) is not HippocampalMemoryState):
        raise ValueError("invalid cortical continuation")
    return fusion, ssm, CortexState(
        RouterState(_vector(cortex.left_router.fatigue,
                            (1, agent.cortex.left_router.num_experts))),
        RouterState(_vector(cortex.right_router.fatigue,
                            (1, agent.cortex.right_router.num_experts))),
        AstrocyteState(_vector(cortex.astrocyte.context, (1, hidden))),
        HippocampalMemoryState(_vector(cortex.hippocampus.fast_weights, (1, hidden, hidden))),
    )


@torch.no_grad()
def advance_fixed_spiking_cortex(
    agent, coordinator, signals, *, circuit_gate, session_id,
    continuation=None, initial_gate_state=None,
):
    """Use real SNN fusion and one existing ANN representation pass, only.

    No capture, action proposal, publishing, optimizer or learned SNN update.
    Serial caller must not change model/coordinator/config during a stream.
    """
    from main_agent import FullConnectomeAGIAgent

    if (type(agent) is not FullConnectomeAGIAgent
            or type(coordinator) is not SensoryAgentCoordinator
            or coordinator.agent is not agent
            or type(circuit_gate) is not FixedSpikingThalamicGate):
        raise TypeError("expected the exact agent, bound coordinator and fixed gate")
    if (type(session_id) is not str or not session_id.strip() or len(session_id) > 128):
        raise ValueError("invalid session identity")
    if (any(module.training for module in agent.modules())
            or any(module.training for module in coordinator.modules())
            or coordinator.plasticity_runtime is not None
            or coordinator.top_down_learning_runtime is not None):
        raise ValueError("explicit eval-mode FP32 coordinator without learning required")
    _execution_precision()  # Reject before touching the native circuit or ANN.
    hidden = coordinator.hidden_dim
    if (type(hidden) is not int or not 1 <= hidden <= 64
            or hidden != agent.cortex.hidden_dim
            or hidden != agent.oscillatory_ssm.hidden_dim
            or not 1 <= len(agent.cortex.left_experts) <= 8
            or not 1 <= len(agent.cortex.right_experts) <= 8):
        raise ValueError("only bounded small cortical entrypoints are supported")
    if type(signals) not in (tuple, list) or len(signals) > 3:
        raise ValueError("bounded explicit encoded input batch required")
    binding, modules, encoders = _binding(agent, coordinator)
    # No silent dropped or duplicated channel in this narrow research path.
    seen = set()
    for signal in signals:
        if type(signal) is not EncodedSensorySignal:
            raise TypeError("expected encoded sensory signal")
        if (type(signal.source) is not str or not signal.source.strip()
                or type(signal.sequence) is not int or signal.sequence < 0
                or type(signal.timestamp_ns) is not int or signal.timestamp_ns < 0):
            raise ValueError("invalid encoded observation metadata")
        channel = coordinator._CHANNELS.get(signal.modality)
        if (channel is None or channel in seen
                or signal.modality.value not in coordinator.projections):
            raise ValueError("unsupported or repeated encoded channel")
        seen.add(channel)
        contract = encoders.get(signal.modality)
        if (contract is None or (signal.encoder_id, signal.encoder_version)
                != (contract.encoder_id, contract.version)):
            raise ValueError("encoded signal provenance differs from bound encoder contract")
        _vector(signal.representation, (contract.output_dim,))
    owners = (agent, coordinator, circuit_gate, *modules)
    prev, ssm, cortex = None, None, None
    if initial_gate_state is not None and continuation is not None:
        raise ValueError("choose SNN-only restore or same-session continuation")
    native = initial_gate_state
    if continuation is not None:
        if (type(continuation) is not SpikingCortexContinuation
                or continuation.session_id != session_id
                or continuation.binding_digest != binding
                or not _same_owners(continuation._owners, owners)
                or type(continuation.gate_state) is not SpikingGateState):
            raise ValueError("continuation belongs to another session or binding")
        prev, ssm, cortex = _copy_ann(
            agent, continuation.previous_fusion, continuation.ssm_state,
            continuation.cortex_state, hidden,
        )
        native = continuation.gate_state
    gate = coordinator.project_signals_through_spiking_gate(
        signals, circuit_gate=circuit_gate, session_id=session_id,
        initial_state=native,
    )
    if gate.status in ("NO_VALID_MODALITY", "NO_SPIKE_RATE"):
        output = field_output = surprise = None
    elif gate.status == "READY":
        raw_fusion = _vector(gate.fused, (1, hidden))
        surprise = (1.0 if prev is None else
                    float(torch.linalg.vector_norm(raw_fusion - prev, dim=-1).mean().item()))
        if not math.isfinite(surprise):
            raise ArithmeticError("nonfinite sensory surprise")
        latent, new_ssm = agent.oscillatory_ssm(raw_fusion, ssm)
        latent = _vector(latent, (1, hidden))
        if cortex is None:
            cortex = agent.cortex.initial_state(1, device=latent.device, dtype=latent.dtype)
        eg, fg, _ = agent.modulator(latent)
        output, new_cortex = agent.cortex(
            latent, surprise=surprise, focus_gain=fg, explore_gain=eg,
            state=cortex, update_state=True, return_state=True,
        )
        output = _vector(output, (1, hidden))
        field_output = _vector(agent.volume_field(output), (1, hidden))
        prev, ssm, cortex = _copy_ann(agent, raw_fusion, new_ssm, new_cortex, hidden)
    else:
        raise ValueError("unknown fixed gate result")
    after_binding, after_modules, _ = _binding(agent, coordinator)
    if (after_binding != binding
            or not _same_owners(after_modules, modules)):
        raise RuntimeError("selected ANN or encoder binding changed during inference")
    next_state = SpikingCortexContinuation(
        session_id, gate.final_state, prev, ssm, cortex, binding, owners,
    )
    return SpikingCortexResult(gate, output, field_output, surprise, next_state)
