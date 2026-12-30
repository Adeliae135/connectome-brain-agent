"""Coordinator joining live sensory capture, thalamic fusion, and top-down learning.

The coordinator deliberately keeps capture adapters and online predictor state
outside the agent module. Projection layers are registered parameters; their
state is persisted separately, and any training objective is caller-owned.
"""
from __future__ import annotations

from dataclasses import dataclass
import time
from typing import Any

import torch
from torch import nn

from .contracts import SensorModality
from .sensory_cortex import EncodedSensorySignal
from .top_down_learning import TopDownPredictionRequest


@dataclass(frozen=True, slots=True)
class SensoryAgentStep:
    """One coordinated sensory-to-agent pass."""

    sensory_step: Any
    agent_result: tuple | None
    modality_mask: torch.Tensor
    prediction_requests: tuple[TopDownPredictionRequest, ...]
    predictions_published: bool = False
    plasticity_reports: tuple[Any, ...] = ()


class SensoryAgentCoordinator(nn.Module):
    """Project encoded senses into the agent's three thalamic input channels.

    Channel order is [screen, camera, audio]. Microphone and system-loopback
    signals share the audio channel but retain their own source/sequence
    identities for top-down prediction matching. Missing channels are zero
    filled and excluded by the explicit modality mask; unavailable sensors
    never become valid observations.

    The wrapped agent and stream runtime are references, not child modules.
    Projection weights are registered parameters, but this inference
    coordinator does not perform gradient updates. Train them through an
    explicit projection objective and persist this module's state_dict
    separately from the agent and the top-down learning runtime state_dict.
    """

    _CHANNELS = {
        SensorModality.SCREEN: 0,
        SensorModality.CAMERA: 1,
        SensorModality.MICROPHONE: 2,
        SensorModality.SYSTEM_AUDIO: 2,
    }

    def __init__(self, agent: nn.Module, stream_runtime: Any) -> None:
        super().__init__()
        if not isinstance(agent, nn.Module):
            raise TypeError("agent must be a torch.nn.Module")
        thalamus = getattr(agent, "thalamus", None)
        screen_projection = getattr(thalamus, "screen_proj", None)
        hidden_dim = getattr(screen_projection, "in_features", None)
        if isinstance(hidden_dim, bool) or not isinstance(hidden_dim, int) or hidden_dim < 1:
            raise TypeError("agent must expose thalamus.screen_proj.in_features")
        if not callable(getattr(stream_runtime, "step", None)):
            raise TypeError("stream_runtime must provide step()")
        cortex = getattr(stream_runtime, "cortex", None)
        if cortex is None or not callable(getattr(cortex, "encoder_descriptor", None)):
            raise TypeError("stream_runtime must expose a SensoryCortex")
        learning_runtime = getattr(stream_runtime, "top_down_learning_runtime", None)
        if learning_runtime is not None:
            if not callable(getattr(learning_runtime, "register_predictor", None)):
                raise TypeError("top-down learning runtime cannot register predictors")
            if not callable(getattr(learning_runtime, "publish_from_cortical_contexts", None)):
                raise TypeError("top-down learning runtime cannot publish cortical predictions")

        self.hidden_dim = hidden_dim
        object.__setattr__(self, "_agent", agent)
        object.__setattr__(self, "_stream_runtime", stream_runtime)
        object.__setattr__(self, "_learning_runtime", learning_runtime)
        object.__setattr__(self, "_plasticity_runtime", None)
        self.projections = nn.ModuleDict()

        parameter = next(agent.parameters(), None)
        device = parameter.device if parameter is not None else torch.device("cpu")
        dtype = parameter.dtype if parameter is not None and parameter.is_floating_point() else torch.float32

        for modality in self._CHANNELS:
            descriptor = cortex.encoder_descriptor(modality)
            if descriptor is None:
                continue
            if descriptor.output_kind != "vector":
                raise ValueError(
                    f"{modality.value} encoder must declare vector output for thalamic fusion"
                )
            self.projections[modality.value] = nn.Linear(
                descriptor.output_dim, hidden_dim, device=device, dtype=dtype
            )
            if learning_runtime is not None:
                try:
                    learning_runtime.predictor_for(
                        modality, descriptor.encoder_id, descriptor.version
                    )
                except KeyError:
                    learning_runtime.register_predictor(
                        modality,
                        descriptor.encoder_id,
                        descriptor.version,
                        context_dim=hidden_dim,
                        embedding_dim=descriptor.output_dim,
                        device=device,
                    )

        if not self.projections:
            raise ValueError("no supported vector sensory encoders are registered")

    @property
    def agent(self) -> nn.Module:
        return self._agent

    def bind_agent(self, agent: nn.Module) -> None:
        """Rebind the coordinator after lifecycle parameter evolution replaces the agent."""
        if not isinstance(agent, nn.Module):
            raise TypeError("agent must be a torch.nn.Module")
        thalamus = getattr(agent, "thalamus", None)
        screen_projection = getattr(thalamus, "screen_proj", None)
        hidden_dim = getattr(screen_projection, "in_features", None)
        if hidden_dim != self.hidden_dim:
            raise ValueError("replacement agent hidden dimension does not match sensory projections")
        object.__setattr__(self, "_agent", agent)

    @property
    def stream_runtime(self) -> Any:
        return self._stream_runtime

    @property
    def top_down_learning_runtime(self) -> Any:
        return self._learning_runtime

    @property
    def plasticity_runtime(self) -> Any:
        return self._plasticity_runtime

    def attach_plasticity_runtime(self, runtime: Any) -> None:
        """Attach an explicit local-plasticity runtime after projections exist."""
        if not callable(getattr(runtime, "observe", None)):
            raise TypeError("plasticity runtime must provide observe()")
        if not callable(getattr(runtime, "to_sections", None)) or not callable(
            getattr(runtime, "load_sections", None)
        ):
            raise TypeError("plasticity runtime must support checkpoint sections")
        modalities = getattr(runtime, "modalities", None)
        if modalities is None or not set(modalities).issubset(
            {SensorModality(key) for key in self.projections.keys()}
        ):
            raise ValueError("plasticity runtime modalities must match coordinator projections")
        projection_for = getattr(runtime, "projection_for", None)
        if not callable(projection_for) or any(
            projection_for(modality) is not self.projections[modality.value]
            for modality in modalities
        ):
            raise ValueError("plasticity runtime must bind the coordinator's exact projection modules")
        object.__setattr__(self, "_plasticity_runtime", runtime)

    def _project_signals(
        self, signals: tuple[EncodedSensorySignal, ...], *,
        device: torch.device, dtype: torch.dtype,
        plasticity_dt_ms: float | None = None,
        plasticity_modulator: float | torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, tuple[Any, ...]]:
        channel_values: list[list[torch.Tensor]] = [[], [], []]
        plasticity_reports: list[Any] = []
        for signal in signals:
            if not isinstance(signal, EncodedSensorySignal):
                raise TypeError("sensory stream signals must be EncodedSensorySignal instances")
            modality = signal.modality
            if modality not in self._CHANNELS:
                continue
            key = modality.value
            if key not in self.projections:
                continue
            descriptor = self._stream_runtime.cortex.encoder_descriptor(modality)
            if descriptor is None or (
                descriptor.encoder_id, descriptor.version
            ) != (signal.encoder_id, signal.encoder_version):
                raise ValueError("encoded signal provenance does not match the active encoder")
            value = signal.representation
            if not isinstance(value, torch.Tensor):
                value = torch.as_tensor(value)
            if value.ndim != 1 or value.numel() != descriptor.output_dim:
                raise ValueError(
                    f"{modality.value} representation must be a vector of {descriptor.output_dim} features"
                )
            if not value.is_floating_point() or not torch.isfinite(value).all():
                raise ValueError("sensory representations must be finite floating-point vectors")
            projection = self.projections[key]
            pre_activity = value.detach().to(device=device, dtype=dtype).unsqueeze(0)
            projected = projection(pre_activity).squeeze(0).detach()
            if self._plasticity_runtime is not None:
                if plasticity_dt_ms is None or plasticity_modulator is None:
                    raise ValueError(
                        "local sensory plasticity requires explicit plasticity_dt_ms "
                        "and signed plasticity_modulator"
                    )
                with torch.no_grad():
                    report = self._plasticity_runtime.observe(
                        modality,
                        signal.source,
                        pre_activity,
                        projected.unsqueeze(0),
                        dt_ms=plasticity_dt_ms,
                        modulator=plasticity_modulator,
                    )
                plasticity_reports.append(report)
            channel_values[self._CHANNELS[modality]].append(projected)

        zero = torch.zeros(self.hidden_dim, device=device, dtype=dtype)
        mask = torch.zeros((1, 3), device=device, dtype=torch.bool)
        channels = []
        for index, values in enumerate(channel_values):
            if values:
                channels.append(torch.stack(values, dim=0).mean(dim=0))
                mask[0, index] = True
            else:
                channels.append(zero)
        return torch.stack(channels, dim=0).unsqueeze(0), mask, tuple(plasticity_reports)

    def project_signals(
        self,
        signals,
        *,
        plasticity_dt_ms: float | None = None,
        plasticity_modulator: float | torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, tuple[Any, ...]]:
        """Project caller-supplied encoded signals without capturing a live stream.

        This is the explicit replay/offline input boundary. Encoder identity,
        version, modality, vector shape, and finite-value checks are identical
        to the live coordinator path.
        """
        try:
            supplied = tuple(signals)
        except TypeError as exc:
            raise TypeError("signals must be an iterable of EncodedSensorySignal values") from exc
        parameter = next(self._agent.parameters(), None)
        device = parameter.device if parameter is not None else torch.device("cpu")
        dtype = (
            parameter.dtype
            if parameter is not None and parameter.is_floating_point()
            else torch.float32
        )
        if self._plasticity_runtime is None and (
            plasticity_dt_ms is not None or plasticity_modulator is not None
        ):
            raise ValueError("sensory plasticity arguments require an attached runtime")
        return self._project_signals(
            supplied,
            device=device,
            dtype=dtype,
            plasticity_dt_ms=plasticity_dt_ms,
            plasticity_modulator=plasticity_modulator,
        )

    def build_prediction_requests(
        self, signals
    ) -> tuple[TopDownPredictionRequest, ...]:
        """Create sequence-addressed prediction requests for supplied signals."""
        try:
            supplied = tuple(signals)
        except TypeError as exc:
            raise TypeError("signals must be an iterable of EncodedSensorySignal values") from exc
        return self._prediction_requests(supplied)

    @staticmethod
    def _prediction_requests(
        signals: tuple[EncodedSensorySignal, ...],
    ) -> tuple[TopDownPredictionRequest, ...]:
        generated_ns = time.time_ns()
        requests = []
        seen: set[tuple[SensorModality, str, int]] = set()
        for signal in signals:
            if signal.modality not in SensoryAgentCoordinator._CHANNELS:
                continue
            target_sequence = signal.sequence + 1
            identity = (signal.modality, signal.source, target_sequence)
            if identity in seen:
                raise ValueError("duplicate source sequence in one sensory step")
            seen.add(identity)
            requests.append(TopDownPredictionRequest(
                batch_index=0,
                modality=signal.modality,
                target_timestamp_ns=generated_ns + 1,
                generated_timestamp_ns=generated_ns,
                encoder_id=signal.encoder_id,
                encoder_version=signal.encoder_version,
                prediction_id=(
                    f"{signal.modality.value}:{signal.source}:{target_sequence}:{generated_ns}"
                ),
                source_region="association_cortex",
                target_source=signal.source,
                target_sequence=target_sequence,
            ))
        return tuple(requests)

    def step(
        self,
        *,
        plasticity_dt_ms: float | None = None,
        plasticity_modulator: float | torch.Tensor | None = None,
        **agent_step_kwargs: Any,
    ) -> SensoryAgentStep:
        """Capture/encode one cycle, fuse available channels, then run the agent.

        Local projection plasticity is opt-in through attach_plasticity_runtime.
        When attached, every observed source requires an explicit simulation
        interval and caller-owned signed third-factor signal.
        """
        reserved = {
            "modality_mask", "top_down_learning_runtime",
            "top_down_prediction_requests",
        }
        overlap = reserved.intersection(agent_step_kwargs)
        if overlap:
            raise TypeError(f"coordinator-owned arguments cannot be overridden: {sorted(overlap)}")

        sensory_step = self._stream_runtime.step()
        signals = tuple(getattr(sensory_step, "encoded_signals", ()))
        parameter = next(self._agent.parameters(), None)
        device = parameter.device if parameter is not None else torch.device("cpu")
        dtype = parameter.dtype if parameter is not None and parameter.is_floating_point() else torch.float32
        if self._plasticity_runtime is None and (
            plasticity_dt_ms is not None or plasticity_modulator is not None
        ):
            raise ValueError("sensory plasticity arguments require an attached runtime")
        channels, modality_mask, plasticity_reports = self._project_signals(
            signals,
            device=device,
            dtype=dtype,
            plasticity_dt_ms=plasticity_dt_ms,
            plasticity_modulator=plasticity_modulator,
        )

        if not bool(modality_mask.any(dim=-1).all()):
            return SensoryAgentStep(
                sensory_step=sensory_step,
                agent_result=None,
                modality_mask=modality_mask,
                prediction_requests=(),
                plasticity_reports=plasticity_reports,
            )

        requests = (
            self._prediction_requests(signals)
            if self._learning_runtime is not None else ()
        )
        result = self._agent.step(
            channels[:, 0, :],
            channels[:, 1, :],
            channels[:, 2, :],
            modality_mask=modality_mask,
            top_down_learning_runtime=self._learning_runtime,
            top_down_prediction_requests=requests,
            **agent_step_kwargs,
        )
        mode = result[5] if isinstance(result, tuple) and len(result) > 5 else None
        predictions_published = bool(requests) and mode not in {
            "IDLE_SKIP", "CEREBELLUM_FAST"
        }
        return SensoryAgentStep(
            sensory_step=sensory_step,
            agent_result=result,
            modality_mask=modality_mask,
            prediction_requests=requests if predictions_published else (),
            predictions_published=predictions_published,
            plasticity_reports=plasticity_reports,
        )


    @torch.no_grad()
    def project_signals_through_spiking_gate(
        self, signals, *, circuit_gate, session_id, initial_state=None,
    ):
        """Explicit offline encoder-to-fixed-circuit fusion, never the live agent step.

        Reuse existing provenance/shape checks and validity mask. Return the
        actual spiking gate result without training, capturing sensors,
        publishing predictions, or executing an agent action.
        """
        if self._plasticity_runtime is not None:
            raise ValueError("fixed spiking fusion requires projection plasticity disabled")
        channels, mask, _ = self.project_signals(signals)
        return self._agent.thalamus.forward_spiking(
            channels[:, 0, :], channels[:, 1, :], channels[:, 2, :],
            modality_mask=mask, circuit_gate=circuit_gate, session_id=session_id,
            initial_state=initial_state,
        )


__all__ = ["SensoryAgentCoordinator", "SensoryAgentStep"]
