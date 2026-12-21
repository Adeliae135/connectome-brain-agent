"""Three-factor local plasticity for sensory-to-thalamus projection synapses.

The runtime owns temporal eligibility traces per (modality, source) stream and
updates the shared nn.Linear weight matrix in place. It never infers reward,
dopamine, or a signed teaching signal from sensory prediction error.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
import threading
from typing import Any, Mapping

import torch
from torch import nn

from core.cortical_activity_events import ThresholdActivitySpikeEncoder
from core.eligibility_traces import ThreeFactorSTDP, ThreeFactorSTDPParameters
from core.plasticity_engine import (
    LocalPlasticityEngine,
    LocalPlasticityParameters,
    LocalPlasticityState,
)
from perception.contracts import SensorModality


@dataclass(frozen=True, slots=True)
class SensoryProjectionPlasticityReport:
    modality: SensorModality
    stream_id: str
    state: LocalPlasticityState
    delta_weights: torch.Tensor
    updated_synapses: int


class _ProjectionPlasticityAdapter:
    def __init__(
        self,
        projection: nn.Linear,
        *,
        encoder: ThresholdActivitySpikeEncoder,
        stdp_parameters: ThreeFactorSTDPParameters,
        local_parameters: LocalPlasticityParameters,
        connectivity_mask: torch.Tensor | None = None,
    ) -> None:
        if not isinstance(projection, nn.Linear):
            raise TypeError("sensory projection must be nn.Linear")
        self.projection = projection
        self.encoder = encoder
        out_features, in_features = projection.weight.shape
        if connectivity_mask is None:
            mask = torch.ones(
                (out_features, in_features),
                device=projection.weight.device,
                dtype=torch.bool,
            )
        else:
            if not isinstance(connectivity_mask, torch.Tensor):
                raise TypeError("connectivity_mask must be a torch.Tensor")
            if connectivity_mask.dtype != torch.bool:
                raise TypeError("connectivity_mask must use torch.bool")
            if tuple(connectivity_mask.shape) != (out_features, in_features):
                raise ValueError(
                    f"connectivity_mask must have shape {(out_features, in_features)}"
                )
            mask = connectivity_mask.to(device=projection.weight.device).contiguous().clone()
        self.connectivity_mask = mask
        self.post_indices, self.pre_indices = torch.nonzero(mask, as_tuple=True)
        self.rule = ThreeFactorSTDP(
            self.pre_indices,
            self.post_indices,
            stdp_parameters,
        )
        self.engine = LocalPlasticityEngine(self.rule, local_parameters)

    def initial_state(self) -> LocalPlasticityState:
        with torch.no_grad():
            weight = self.projection.weight.detach()
            edge_weights = weight[self.post_indices, self.pre_indices].abs().clone()
        return self.engine.initial_state(
            1,
            self.projection.in_features,
            self.projection.out_features,
            device=weight.device,
            dtype=weight.dtype,
            initial_weights=edge_weights,
        )

    def synchronize_weights(self, state: LocalPlasticityState) -> LocalPlasticityState:
        with torch.no_grad():
            live = self.projection.weight.detach()[
                self.post_indices, self.pre_indices
            ].abs().reshape(1, -1).clone()
        return replace(
            state,
            three_factor=replace(state.three_factor, weights=live),
        )

    def step(
        self,
        pre_activity: torch.Tensor,
        post_activity: torch.Tensor,
        state: LocalPlasticityState,
        *,
        dt_ms: float,
        modulator: float | torch.Tensor,
    ) -> tuple[LocalPlasticityState, torch.Tensor]:
        expected_pre = (1, self.projection.in_features)
        expected_post = (1, self.projection.out_features)
        if tuple(pre_activity.shape) != expected_pre:
            raise ValueError(f"pre_activity must have shape {expected_pre}")
        if tuple(post_activity.shape) != expected_post:
            raise ValueError(f"post_activity must have shape {expected_post}")
        weight = self.projection.weight
        if pre_activity.device != weight.device or post_activity.device != weight.device:
            raise ValueError("activities and projection weights must share a device")
        if pre_activity.dtype != weight.dtype or post_activity.dtype != weight.dtype:
            raise ValueError("activities and projection weights must share a dtype")
        if not pre_activity.is_floating_point() or not post_activity.is_floating_point():
            raise TypeError("activities must be floating-point tensors")
        if not torch.isfinite(pre_activity).all() or not torch.isfinite(post_activity).all():
            raise ValueError("activities must be finite")

        # Pre- and postsynaptic populations may have different widths for
        # modality projections; encode each population independently rather
        # than using the equal-shape cortical activity-pair contract.
        threshold = float(self.encoder.threshold)
        pre_spikes = pre_activity.detach().abs() >= threshold
        post_spikes = post_activity.detach().abs() >= threshold
        synchronized = self.synchronize_weights(state)
        result = self.engine.step(
            pre_spikes,
            post_spikes,
            synchronized,
            dt_ms=dt_ms,
            modulator=modulator,
        )
        with torch.no_grad():
            raw = self.projection.weight
            selected = raw[self.post_indices, self.pre_indices]
            signs = torch.where(selected >= 0, torch.ones_like(selected), -torch.ones_like(selected))
            raw[self.post_indices, self.pre_indices] = (
                signs * result.state.three_factor.weights.reshape(-1)
            )
        return result.state, result.delta_weights


class SensoryProjectionPlasticityRuntime:
    """Apply explicit three-factor local updates to modality projection weights.

    Each modality has one shared projection matrix. Each source owns independent
    pre/post traces and eligibility, while the latest shared matrix remains
    authoritative. Optional Boolean connectivity masks restrict local plasticity
    to caller-declared anatomical edges; projection inference remains dense.
    Updates are serialized within this runtime instance.

    Call observe only under torch.no_grad(), with a caller-owned signed
    modulator and a positive simulation dt. Prediction-error magnitude is not
    accepted implicitly and is not interpreted as reward or dopamine.
    """

    FORMAT_VERSION = 1

    def __init__(
        self,
        projections: Mapping[SensorModality, nn.Linear],
        *,
        encoder: ThresholdActivitySpikeEncoder | None = None,
        stdp_parameters: ThreeFactorSTDPParameters | None = None,
        local_parameters: LocalPlasticityParameters | None = None,
        connectivity_masks: Mapping[SensorModality, torch.Tensor] | None = None,
    ) -> None:
        if not isinstance(projections, Mapping) or not projections:
            raise ValueError("projections must be a non-empty modality mapping")
        self.encoder = encoder or ThresholdActivitySpikeEncoder()
        if not isinstance(self.encoder, ThresholdActivitySpikeEncoder):
            raise TypeError("encoder must be a ThresholdActivitySpikeEncoder")
        stdp = stdp_parameters or ThreeFactorSTDPParameters(
            weight_min=0.0, weight_max=2.0
        )
        local = local_parameters or LocalPlasticityParameters()
        if connectivity_masks is not None and (
            not isinstance(connectivity_masks, Mapping)
            or not set(connectivity_masks).issubset(set(projections))
        ):
            raise ValueError("connectivity_masks keys must be a subset of projections")
        self._adapters: dict[SensorModality, _ProjectionPlasticityAdapter] = {}
        self._states: dict[SensorModality, dict[str, LocalPlasticityState]] = {}
        self._lock = threading.RLock()
        for modality, projection in projections.items():
            if not isinstance(modality, SensorModality):
                raise TypeError("projection keys must be SensorModality values")
            self._adapters[modality] = _ProjectionPlasticityAdapter(
                projection,
                encoder=self.encoder,
                stdp_parameters=stdp,
                local_parameters=local,
                connectivity_mask=(
                    None if connectivity_masks is None else connectivity_masks.get(modality)
                ),
            )
            self._states[modality] = {}

    @property
    def modalities(self) -> tuple[SensorModality, ...]:
        return tuple(sorted(self._adapters, key=lambda item: item.value))

    def projection_for(self, modality: SensorModality) -> nn.Linear:
        try:
            return self._adapters[modality].projection
        except KeyError as exc:
            raise KeyError(f"no sensory projection is registered for {modality}") from exc

    def validate_execution(self) -> None:
        if torch.is_grad_enabled():
            raise RuntimeError(
                "sensory projection local plasticity requires torch.no_grad()"
            )
        for modality, adapter in self._adapters.items():
            if adapter.projection.weight.grad is not None:
                raise RuntimeError(
                    f"{modality.value} projection has a pending gradient; "
                    "finish or clear gradient-based updates before local plasticity"
                )

    def observe(
        self,
        modality: SensorModality,
        stream_id: str,
        pre_activity: torch.Tensor,
        post_activity: torch.Tensor,
        *,
        dt_ms: float,
        modulator: float | torch.Tensor,
    ) -> SensoryProjectionPlasticityReport:
        if not isinstance(modality, SensorModality):
            raise TypeError("modality must be a SensorModality")
        if not isinstance(stream_id, str) or not stream_id.strip():
            raise ValueError("stream_id must be a non-empty string")
        self.validate_execution()
        try:
            adapter = self._adapters[modality]
        except KeyError as exc:
            raise KeyError(f"no sensory projection is registered for {modality.value}") from exc

        with self._lock:
            streams = self._states[modality]
            state = streams.get(stream_id)
            if state is None:
                state = adapter.initial_state()
            next_state, delta = adapter.step(
                pre_activity,
                post_activity,
                state,
                dt_ms=dt_ms,
                modulator=modulator,
            )
            streams[stream_id] = next_state
            return SensoryProjectionPlasticityReport(
                modality=modality,
                stream_id=stream_id,
                state=next_state,
                delta_weights=delta,
                updated_synapses=int(torch.count_nonzero(delta).item()),
            )

    def to_sections(self) -> dict[str, Any]:
        with self._lock:
            return {
                "sensory_projection_plasticity": {
                    "format_version": self.FORMAT_VERSION,
                    "encoder_threshold": float(self.encoder.threshold),
                    "modalities": {
                        modality.value: {
                            "engine_fingerprint": adapter.engine.config_fingerprint,
                            "streams": {
                                stream_id: state.to_sections()
                                for stream_id, state in self._states[modality].items()
                            },
                        }
                        for modality, adapter in self._adapters.items()
                    },
                }
            }

    def load_sections(self, sections: Mapping[str, Any]) -> None:
        try:
            payload = sections["sensory_projection_plasticity"]
            version = payload["format_version"]
            threshold = payload["encoder_threshold"]
            modalities = payload["modalities"]
        except (KeyError, TypeError) as exc:
            raise ValueError(
                "checkpoint is missing sensory projection plasticity state"
            ) from exc
        if version != self.FORMAT_VERSION:
            raise ValueError("unsupported sensory projection plasticity format version")
        if float(threshold) != float(self.encoder.threshold):
            raise ValueError("sensory projection spike encoder configuration does not match")
        if not isinstance(modalities, Mapping) or set(modalities) != {
            modality.value for modality in self._adapters
        }:
            raise ValueError("checkpoint modalities do not match sensory projection topology")

        restored: dict[SensorModality, dict[str, LocalPlasticityState]] = {}
        for modality, adapter in self._adapters.items():
            item = modalities[modality.value]
            if item.get("engine_fingerprint") != adapter.engine.config_fingerprint:
                raise ValueError(
                    f"{modality.value} projection plasticity configuration does not match"
                )
            streams = item.get("streams")
            if not isinstance(streams, Mapping):
                raise ValueError("checkpoint sensory projection streams must be a mapping")
            restored_streams: dict[str, LocalPlasticityState] = {}
            for stream_id, stream_sections in streams.items():
                if not isinstance(stream_id, str) or not stream_id.strip():
                    raise ValueError("checkpoint stream IDs must be non-empty strings")
                state = LocalPlasticityState.from_sections(
                    stream_sections,
                    expected_config_fingerprint=adapter.rule.config_fingerprint,
                    expected_engine_fingerprint=adapter.engine.config_fingerprint,
                    device=adapter.projection.weight.device,
                    dtype=adapter.projection.weight.dtype,
                )
                expected_edges = (1, adapter.rule.pre_indices.numel())
                if state.three_factor.weights.shape != expected_edges:
                    raise ValueError("checkpoint state does not match projection topology")
                if state.three_factor.pre_trace.shape != (1, adapter.projection.in_features):
                    raise ValueError("checkpoint pre-trace does not match projection input width")
                if state.three_factor.post_trace.shape != (1, adapter.projection.out_features):
                    raise ValueError("checkpoint post-trace does not match projection output width")
                restored_streams[stream_id] = state
            restored[modality] = restored_streams

        with self._lock:
            self._states = restored


__all__ = [
    "SensoryProjectionPlasticityReport",
    "SensoryProjectionPlasticityRuntime",
]
