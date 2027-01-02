"""Opt-in fixed AdEx sensory-fusion research bridge, not a trained gate.

No live sensor capture, action, learning, model promotion, or empirical
assignment. Each channel has independent, caller-owned numerical state.
"""
from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass, replace
import hashlib
import json
import math

import torch

from core.connectivity.sparse_connectivity import SparseConnectivity
from core.dynamics.heterogeneous_adex_circuit import (
    HeterogeneousCircuitConfiguration, HeterogeneousCircuitState,
)
from core.execution.fixed_execution import prepare_fixed_circuit
from core.multiscale.adaptive_resolution import ResolutionTier
from core.multiscale.cross_scale_signals import spikes_to_rate


CHANNELS = ("screen", "camera", "audio")
_SECTION = "fixed_spiking_thalamic_gate"
_NEURON = "heterogeneous_adex_runtime"
_CIRCUIT = "heterogeneous_adex_circuit"
_SCHEMA = 1
_MAX_LOGICAL_STEP = (1 << 63) - 1


def _keys(value, expected):
    if type(value) is not dict or set(value) != set(expected):
        raise ValueError("malformed or unexpected checkpoint fields")


def _hex_digest(value):
    return (type(value) is str and len(value) == 64
            and all(ch in "0123456789abcdef" for ch in value))


def _session(value):
    if type(value) is not str or not value.strip() or len(value) > 128:
        raise ValueError("session_id must be a nonempty bounded string")
    return value


def _json_hash(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
                                     allow_nan=False).encode("utf-8")).hexdigest()


def _digest(value):
    """Integrity, not authentication; only called on validated small records."""
    def encode(item):
        if torch.is_tensor(item):
            raw = bytes(item.detach().contiguous().reshape(-1).view(torch.uint8).tolist())
            return ["tensor", str(item.dtype), list(item.shape), hashlib.sha256(raw).hexdigest()]
        if type(item) is dict:
            return ["dict", [[k, encode(item[k])] for k in sorted(item)]]
        if type(item) is list:
            return ["list", [encode(x) for x in item]]
        if item is None or type(item) in (int, float, str, bool):
            return ["scalar", item]
        raise ValueError("unsupported checkpoint value")
    return _json_hash(encode(value))


def _number(value, name):
    if type(value) not in (float, int):
        raise ValueError(f"{name} must be finite")
    try:
        number = float(value)
    except OverflowError as exc:
        raise ValueError(f"{name} must be finite") from exc
    if not math.isfinite(number):
        raise ValueError(f"{name} must be finite")
    return number


def _same_metadata(value, expected):
    """Exact primitive metadata comparison, rejecting arbitrary objects."""
    if type(value) is not type(expected):
        return False
    if type(expected) is dict:
        return set(value) == set(expected) and all(
            _same_metadata(value[k], v) for k, v in expected.items())
    if type(expected) is list:
        return len(value) == len(expected) and all(
            _same_metadata(a, b) for a, b in zip(value, expected))
    return value == expected


def _copy_tensor(t):
    return t.detach().clone().contiguous()


def _unique_storage(tensor, seen):
    # All native state tensors have nonempty fixed shapes. An overlapping
    # checkpoint storage is invalid even when the current values match.
    if tensor.layout != torch.strided or not tensor.is_contiguous() or tensor.storage_offset() != 0:
        raise ValueError("native state storage must be contiguous and independently owned")
    storage = tensor.untyped_storage()
    start = storage.data_ptr()
    count = storage.nbytes()
    if start <= 0 or count < tensor.numel() * tensor.element_size():
        raise ValueError("invalid native state storage byte range")
    end = start + count
    # Different storage objects can refer to overlapping portions of the
    # same external buffer (e.g. frombuffer with different byte offsets).
    if any(start < other_end and other_start < end for other_start, other_end in seen):
        raise ValueError("native checkpoint contains aliased tensor storage")
    seen.append((start, end))


@dataclass(frozen=True)
class SpikingGateState:
    session_id: str
    binding_fingerprint: str
    # Fixed screen/camera/audio order; None means never advanced.
    channels: tuple[HeterogeneousCircuitState | None, ...]

    @property
    def logical_steps(self):
        return tuple(0 if x is None else x.neuron.logical_step for x in self.channels)


@dataclass(frozen=True)
class SpikingGateResult:
    status: str
    fused: torch.Tensor | None
    weights: torch.Tensor | None
    baseline_weights: torch.Tensor | None
    rates_hz: torch.Tensor
    modality_mask: torch.Tensor
    final_state: SpikingGateState


class FixedSpikingThalamicGate:
    """Explicit one-session, bounded CPU reference gate for manufactured inputs.

    The caller supplies a small fixed circuit with a synthetic source digest.
    Each channel gets an independent snapshot bound to its own provenance.
    The ANN attention weights are an engineering current encoder, not pA
    measurements. Firing rates are the numerical output of the actual AdEx
    circuit. Normalization across channels is external, not neural inhibition.
    """

    def __init__(self, configuration: HeterogeneousCircuitConfiguration, *,
                 synthetic_source_sha256: str, window_steps: int,
                 current_offset_pA: float, current_gain_pA: float):
        if type(configuration) is not HeterogeneousCircuitConfiguration:
            raise TypeError("expected a fixed heterogeneous circuit configuration")
        c = configuration
        if not _hex_digest(synthetic_source_sha256) or c.provenance_fingerprint != synthetic_source_sha256:
            raise ValueError("explicit matching synthetic source digest required")
        if c.plasticity_parameters is not None or c.excitatory_budget_nS is not None:
            raise ValueError("plasticity is not supported by this gate")
        graph = c.connectivity
        graph.__post_init__()
        if (graph.device.type != "cpu" or graph.dtype not in (torch.float32, torch.float64)
                or graph.n_pre != graph.n_post or graph.n_pre > 16 or graph.edge_count > 256
                or c.max_delay > 16 or any(len(x) > 128 for x in c.neurons.neuron_ids)):
            raise ValueError("only bounded CPU fixed circuits are supported")
        if type(window_steps) is not int or not 1 <= window_steps <= 64:
            raise ValueError("window_steps must be an integer in [1, 64]")
        if not 0.05 <= _number(c.dt_ms, "dt_ms") <= 1.0 or type(c.substeps) is not int or not 1 <= c.substeps <= 8:
            raise ValueError("unsupported timestep or substep count")
        offset = _number(current_offset_pA, "current_offset_pA")
        gain = _number(current_gain_pA, "current_gain_pA")
        if offset < 0 or gain < 0 or offset + gain > 5000:
            raise ValueError("current mapping must stay in [0, 5000] pA")
        # Copy once, never retain caller-owned graph tensors. Per-channel
        # provenance prevents a native state being restored to another lane.
        original_fingerprint = c.fingerprint()
        bindings = []
        for channel in CHANNELS:
            clone = SparseConnectivity(
                _copy_tensor(graph.pre_indices), _copy_tensor(graph.post_indices),
                _copy_tensor(graph.weights_nS), _copy_tensor(graph.is_inhibitory),
                graph.n_pre, graph.n_post,
            )
            provenance = _json_hash([_SECTION, synthetic_source_sha256, channel])
            bindings.append(replace(c, neurons=deepcopy(c.neurons), connectivity=clone,
                                    conductance=deepcopy(c.conductance),
                                    provenance_fingerprint=provenance))
        self._configs = tuple(bindings)
        self._prepared = tuple(prepare_fixed_circuit(item, profile="reference") for item in bindings)
        self._manifest = {
            "purpose": "manufactured_input_fixed_gate",
            "profile": "reference",
            "channel_order": list(CHANNELS),
            "source_sha256": synthetic_source_sha256,
            "source_config_fingerprint": original_fingerprint,
            "channel_config_fingerprints": [item.fingerprint() for item in bindings],
            "neuron_ids": list(c.neurons.neuron_ids),
            "dt_ms": float(c.dt_ms), "substeps": c.substeps, "window_steps": window_steps,
            "dtype": str(graph.dtype), "offset_pA": offset, "gain_pA": gain,
            "absence_policy": "pause_without_simulation",
        }
        self._binding = _json_hash(self._manifest)
        self._steps = window_steps
        self._offset = offset
        self._gain = gain

    def _check_binding(self):
        if (_json_hash(self._manifest) != self._binding
                or self._steps != self._manifest["window_steps"]
                or self._offset != self._manifest["offset_pA"] or self._gain != self._manifest["gain_pA"]
                or len(self._configs) != 3 or len(self._prepared) != 3):
            raise ValueError("gate binding changed")
        for i, (config, prepared) in enumerate(zip(self._configs, self._prepared)):
            expected = self._manifest["channel_config_fingerprints"][i]
            if config.fingerprint() != expected or prepared.config_fingerprint != expected:
                raise ValueError("gate circuit binding changed")

    def initial_state(self, session_id):
        return SpikingGateState(_session(session_id), self._binding, (None, None, None))

    def _validate_state(self, state, session_id):
        if (type(state) is not SpikingGateState or _session(state.session_id) != _session(session_id)
                or state.binding_fingerprint != self._binding
                or type(state.channels) is not tuple or len(state.channels) != 3):
            raise ValueError("gate state session or binding does not match")
        seen = []
        for native, config in zip(state.channels, self._configs):
            if native is None:
                continue
            if type(native) is not HeterogeneousCircuitState or native.plasticity is not None:
                raise ValueError("expected fixed circuit state")
            native.validate(config)
            if (native.neuron.neuron.voltage_mV.shape[0] != 1
                    or not self._steps <= native.neuron.logical_step <= _MAX_LOGICAL_STEP
                    or native.neuron.logical_step % self._steps):
                raise ValueError("gate state batch or window clock does not match")
            for tensor in (native.neuron.neuron.voltage_mV, native.neuron.neuron.adaptation_pA,
                           native.synapse.excitatory_nS, native.synapse.inhibitory_nS,
                           native.pending_excitatory_nS, native.pending_inhibitory_nS):
                _unique_storage(tensor, seen)

    def _clone_native(self, native, index):
        if native is None:
            return None
        config = self._configs[index]
        return HeterogeneousCircuitState.from_sections(
            native.to_sections(config), config,
            expected_logical_step=native.neuron.logical_step,
        )

    def to_sections(self, state: SpikingGateState):
        self._check_binding()
        if type(state) is not SpikingGateState:
            raise ValueError("expected gate state")
        self._validate_state(state, state.session_id)
        channels = []
        for i, item in enumerate(state.channels):
            channels.append({"channel": CHANNELS[i], "logical_step": state.logical_steps[i],
                             "native": None if item is None else item.to_sections(self._configs[i])})
        payload = {"schema_version": _SCHEMA, "session_id": state.session_id,
                   "binding": self._binding, "manifest": deepcopy(self._manifest),
                   "channels": channels}
        return {_SECTION: {"payload": payload, "sha256": _digest(payload)}}

    def _validate_native_record(self, native, step, index, seen):
        # Validate exact outer/nested field sets and tensor size/device/dtype
        # before computing a digest or constructing a simulator state.
        config = self._configs[index]
        count = config.connectivity.n_pre
        _keys(native, (_NEURON, _CIRCUIT))
        n, c = native[_NEURON], native[_CIRCUIT]
        _keys(n, ("schema_version", "logical_step", "config_fingerprint", "neuron_ids",
                  "voltage_mV", "adaptation_pA"))
        _keys(c, ("schema_version", "logical_step", "config_fingerprint", "excitatory_nS",
                  "inhibitory_nS", "pending_excitatory_nS", "pending_inhibitory_nS"))
        for record in (n, c):
            if (type(record["schema_version"]) is not int or record["schema_version"] != 1
                    or type(record["logical_step"]) is not int or record["logical_step"] != step
                    or not _hex_digest(record["config_fingerprint"])):
                raise ValueError("invalid nested checkpoint version or logical step")
        if (type(n["neuron_ids"]) is not list
                or not all(type(x) is str for x in n["neuron_ids"])
                or n["neuron_ids"] != list(config.neurons.neuron_ids)
                or c["config_fingerprint"] != config.fingerprint()
                or n["config_fingerprint"] != config.neurons.fingerprint(
                    dt_ms=config.dt_ms, substeps=config.substeps)):
            raise ValueError("nested neuron identity or channel graph fingerprint mismatch")
        for record, name, shape in (
            (n, "voltage_mV", (1, count)), (n, "adaptation_pA", (1, count)),
            (c, "excitatory_nS", (1, count)), (c, "inhibitory_nS", (1, count)),
            (c, "pending_excitatory_nS", (config.max_delay, 1, count)),
            (c, "pending_inhibitory_nS", (config.max_delay, 1, count)),
        ):
            value = record[name]
            if (not torch.is_tensor(value) or value.layout != torch.strided
                    or value.device.type != "cpu" or value.dtype != config.connectivity.dtype
                    or tuple(value.shape) != shape or not bool(torch.isfinite(value).all())):
                raise ValueError("invalid bounded native tensor")
            _unique_storage(value, seen)
            if record is c and bool((value < 0).any()):
                raise ValueError("negative native conductance")

    def from_sections(self, sections, *, session_id):
        """Restore staged copies; never mutate a running session."""
        self._check_binding()
        _keys(sections, (_SECTION,))
        envelope = sections[_SECTION]
        _keys(envelope, ("payload", "sha256"))
        payload = envelope["payload"]
        _keys(payload, ("schema_version", "session_id", "binding", "manifest", "channels"))
        if (type(payload["schema_version"]) is not int or payload["schema_version"] != _SCHEMA
                or _session(payload["session_id"]) != _session(session_id)
                or not _hex_digest(payload["binding"]) or payload["binding"] != self._binding
                or not _hex_digest(envelope["sha256"])):
            raise ValueError("checkpoint schema, session or binding mismatch")
        # The manifest is fixed metadata, not an extensible untrusted object.
        # Exact types/values are checked via the canonical serialized form.
        _keys(payload["manifest"], self._manifest)
        if (not _same_metadata(payload["manifest"], self._manifest)
                or _json_hash(payload["manifest"]) != self._binding):
            raise ValueError("checkpoint manifest mismatch")
        entries = payload["channels"]
        if type(entries) is not list or len(entries) != 3:
            raise ValueError("expected three ordered channel records")
        seen = []
        for i, entry in enumerate(entries):
            _keys(entry, ("channel", "logical_step", "native"))
            step = entry["logical_step"]
            if (type(entry["channel"]) is not str or entry["channel"] != CHANNELS[i]
                    or type(step) is not int or not 0 <= step <= _MAX_LOGICAL_STEP or step % self._steps):
                raise ValueError("invalid channel order or window clock")
            if (entry["native"] is None) != (step == 0):
                raise ValueError("missing or unexpected channel state")
            if step:
                self._validate_native_record(entry["native"], step, i, seen)
        if envelope["sha256"] != _digest(payload):
            raise ValueError("gate checkpoint integrity digest mismatch")
        state = SpikingGateState(session_id, self._binding, tuple(
            None if x["native"] is None else HeterogeneousCircuitState.from_sections(
                x["native"], self._configs[i], expected_logical_step=x["logical_step"])
            for i, x in enumerate(entries)))
        self._validate_state(state, session_id)
        return state

    @torch.no_grad()
    def advance(self, thalamus, embeddings, mask, *, session_id, initial_state=None):
        """Use observed-channel ANN logits to drive independent real AdEx chunks.

        Missing input tensors may be None or arbitrary placeholders; mask=False
        means they are never inspected/projected/simulated. One batch row only.
        Zero valid firing abstains instead of silently choosing a baseline.
        """
        return self._advance(thalamus, embeddings, mask, session_id=session_id,
                             initial_state=initial_state)

    @torch.no_grad()
    def _advance(self, thalamus, embeddings, mask, *, session_id, initial_state=None,
                 fixture_left_pA=None, fixture_receipt=False):
        """Internal shared step; supplied left-current data is evaluation-only."""
        if type(fixture_receipt) is not bool or (fixture_left_pA is not None and not fixture_receipt):
            raise ValueError("invalid fixture receipt flag")
        from perception.thalamus_gate import ThalamusAttentionGate
        self._check_binding()
        if not isinstance(thalamus, ThalamusAttentionGate) or thalamus.training:
            raise ValueError("explicit evaluation-mode ThalamusAttentionGate required")
        if type(embeddings) not in (tuple, list) or len(embeddings) != 3:
            raise ValueError("expected three channel positions")
        if (not torch.is_tensor(mask) or mask.dtype != torch.bool or mask.device.type != "cpu"
                or mask.layout != torch.strided or mask.shape != (1, 3)):
            raise ValueError("validity mask must be [1, 3] CPU bool")
        mask = _copy_tensor(mask)
        session_id = _session(session_id)
        state = self.initial_state(session_id) if initial_state is None else initial_state
        self._validate_state(state, session_id)
        configs = self._configs
        dtype = configs[0].connectivity.dtype
        modules = (thalamus.screen_proj, thalamus.camera_proj, thalamus.audio_proj)
        hidden_dim = modules[0].in_features
        if not 1 <= hidden_dim <= 4096:
            raise ValueError("unsupported hidden width")
        if any(p.dtype != dtype or p.device.type != "cpu" or not bool(torch.isfinite(p).all())
               for p in thalamus.parameters()):
            raise ValueError("gate parameters must be finite CPU values matching circuit dtype")
        if fixture_left_pA is not None:
            if not fixture_receipt or type(fixture_left_pA) is not tuple or len(fixture_left_pA) != 3:
                raise ValueError("invalid fixture left-current lanes")
            staged = []
            for i, tape in enumerate(fixture_left_pA):
                if not bool(mask[0, i]):
                    if tape is not None:
                        raise ValueError("absent lane cannot consume current")
                    staged.append(None)
                    continue
                if (type(tape) is not torch.Tensor or tape.device.type != "cpu"
                        or tape.dtype != dtype or tape.layout != torch.strided
                        or tape.shape != (self._steps, 1, configs[i].connectivity.n_pre)
                        or tape.requires_grad or not bool(torch.isfinite(tape).all())):
                    raise ValueError("invalid fixture left-current tensor")
                staged.append(_copy_tensor(tape))
            fixture_left_pA = tuple(staged)
        applied = [None, None, None]
        rates = torch.zeros((1, 3), dtype=dtype)
        # Clone paused states as well; neither a successful result nor an
        # exception aliases the caller's checkpoint.
        next_states = [self._clone_native(item, i) for i, item in enumerate(state.channels)]
        def finish(status, fused=None, weights=None, baseline=None):
            next_state = SpikingGateState(session_id, self._binding, tuple(next_states))
            self._validate_state(next_state, session_id)
            result = SpikingGateResult(status, fused, weights, baseline, rates, mask, next_state)
            return (result, tuple(applied)) if fixture_receipt else result
        if not bool(mask.any()):
            return finish("NO_VALID_MODALITY")
        projected = []
        for i, (module, value) in enumerate(zip(modules, embeddings)):
            if not bool(mask[0, i]):
                projected.append(torch.zeros((1, hidden_dim), dtype=dtype))
                continue
            if (not torch.is_tensor(value) or value.layout != torch.strided
                    or value.device.type != "cpu" or value.dtype != dtype
                    or value.shape != (1, hidden_dim) or not bool(torch.isfinite(value).all())):
                raise ValueError("invalid observed modality embedding")
            projected.append(module(value))
        projected = torch.stack(projected, dim=1)
        logits = thalamus.spotlight_gate(projected.flatten(start_dim=1))
        if not bool(torch.isfinite(projected).all()) or not bool(torch.isfinite(logits).all()):
            raise ValueError("nonfinite thalamic projection")
        # Only this explicit path uses -inf: finite minimum masking can
        # assign probability to an absent lane tied with a valid extreme logit.
        # The mask was already checked to contain at least one observed lane.
        baseline = torch.softmax(logits.masked_fill(~mask, float("-inf")), dim=-1)
        if not bool(torch.isfinite(baseline).all()) or bool((baseline[~mask] != 0).any()):
            raise ArithmeticError("invalid masked baseline probability")
        for i, (config, prepared) in enumerate(zip(configs, self._prepared)):
            if not bool(mask[0, i]):
                continue
            scalar = self._offset + self._gain * float(baseline[0, i])
            current = torch.full((self._steps, 1, config.connectivity.n_pre), scalar, dtype=dtype)
            if fixture_left_pA is not None:
                eta = fixture_left_pA[i]
                current = torch.where(eta == 0, current, current + eta)
                if not bool(torch.isfinite(current).all()):
                    raise ValueError("nonfinite fixture applied current")
            if fixture_receipt:
                applied[i] = hashlib.sha256(bytes(current.contiguous().reshape(-1).view(torch.uint8).tolist())).hexdigest()
            native = next_states[i]
            start = 0 if native is None else native.neuron.logical_step
            if start > _MAX_LOGICAL_STEP - self._steps:
                raise ValueError("gate channel logical clock would overflow")
            result = prepared.simulate(current, initial_state=native)
            if result.final_state.neuron.logical_step != start + self._steps:
                raise ArithmeticError("unexpected native clock advancement")
            if (result.spikes.dtype != torch.bool
                    or result.spikes.shape != (self._steps, 1, config.connectivity.n_pre)):
                raise ArithmeticError("unexpected native spike trace")
            signal = spikes_to_rate(result.spikes, tier=ResolutionTier.MESO,
                                    dt_ms=config.dt_ms, bin_steps=self._steps, logical_start_step=start)
            rates[0, i] = signal.values[0, 0].to(dtype=dtype).mean()
            # Return independent native snapshots even if the backend changes
            # internal storage. Do not publish any state until all calls pass.
            next_states[i] = self._clone_native(result.final_state, i)
        total = rates.sum()
        if not bool(torch.isfinite(rates).all()) or bool((rates < 0).any()) or not bool(torch.isfinite(total)):
            raise ArithmeticError("invalid circuit firing-rate output")
        if not bool(total > 0):
            return finish("NO_SPIKE_RATE", baseline=baseline)
        weights = rates / total
        fused = (weights.unsqueeze(-1) * projected).sum(dim=1)
        if not bool(torch.isfinite(fused).all()):
            raise ArithmeticError("nonfinite circuit fusion output")
        return finish("READY", fused=fused, weights=weights, baseline=baseline)
