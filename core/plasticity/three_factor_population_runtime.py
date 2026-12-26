"""Recurrent LIF population runtime with reward-modulated three-factor STDP.

This reference backend integrates local eligibility updates into the same
conductance-based recurrent loop as the Pair-STDP population runtime. Reward
modulators are supplied explicitly as a time-indexed signal; this module does
not infer reward, dopamine, or reward-prediction error.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
import json
import math
from typing import Any, Mapping

import torch

from core.adaptive_dynamics import (
    ConductanceState,
    ConductanceSynapseParameters,
    ConductanceSynapses,
)
from core.eligibility_traces import (
    ThreeFactorSTDP,
    ThreeFactorSTDPParameters,
    ThreeFactorSTDPState,
)
from core.neuron_dynamics import LIFNeuron, LIFParameters, LIFState
from core.plasticity_engine import (
    LocalPlasticityEngine,
    LocalPlasticityParameters,
    LocalPlasticityState,
)
from core.sparse_connectivity import SparseConnectivity, SparseEventProjector


@dataclass
class ThreeFactorPopulationRuntimeState:
    """All dynamic state needed to resume a three-factor recurrent population."""

    neuron: LIFState
    synapse: ConductanceState
    plasticity: ThreeFactorSTDPState
    pending_excitatory_nS: torch.Tensor
    pending_inhibitory_nS: torch.Tensor
    logical_step: int = 0
    config_fingerprint: str = ""
    local_plasticity: LocalPlasticityState | None = None

    def to_sections(self) -> dict[str, Any]:
        values = {
            "three_factor_recurrent_population": {
                "logical_step": self.logical_step,
                "config_fingerprint": self.config_fingerprint,
                "neuron_voltage_mV": self.neuron.voltage_mV,
                "neuron_refractory_remaining_ms": self.neuron.refractory_remaining_ms,
                "synapse_excitatory_nS": self.synapse.excitatory_nS,
                "synapse_inhibitory_nS": self.synapse.inhibitory_nS,
                "plasticity": self.plasticity.to_sections()["three_factor_stdp"],
                "pending_excitatory_nS": self.pending_excitatory_nS,
                "pending_inhibitory_nS": self.pending_inhibitory_nS,
            }
        }
        if self.local_plasticity is not None:
            values["three_factor_recurrent_population"]["local_plasticity"] = {
                "hebbian_trace": self.local_plasticity.hebbian_trace,
                "engine_fingerprint": self.local_plasticity.engine_fingerprint,
            }
        return values

    @classmethod
    def from_sections(
        cls,
        sections: Mapping[str, Any],
        *,
        expected_config_fingerprint: str,
        expected_plasticity_fingerprint: str,
        expected_local_plasticity_fingerprint: str | None = None,
        device: str | torch.device = "cpu",
        dtype: torch.dtype = torch.float32,
    ) -> "ThreeFactorPopulationRuntimeState":
        try:
            values = sections["three_factor_recurrent_population"]
            logical_step = values["logical_step"]
            fingerprint = values["config_fingerprint"]
            if isinstance(logical_step, bool) or not isinstance(logical_step, int) or logical_step < 0:
                raise ValueError("logical_step must be a non-negative integer")
            if fingerprint != expected_config_fingerprint:
                raise ValueError("three-factor population checkpoint configuration does not match")

            def tensor(name: str) -> torch.Tensor:
                value = values[name]
                if not torch.is_tensor(value):
                    raise TypeError(f"{name} must be a tensor")
                restored = value.to(device=device, dtype=dtype).contiguous()
                if not torch.isfinite(restored).all():
                    raise ValueError(f"{name} must be finite")
                return restored

            plasticity = ThreeFactorSTDPState.from_sections(
                {"three_factor_stdp": values["plasticity"]},
                expected_config_fingerprint=expected_plasticity_fingerprint,
                device=device,
                dtype=dtype,
            )
            local_state = None
            local_values = values.get("local_plasticity")
            if expected_local_plasticity_fingerprint is None:
                if local_values is not None:
                    raise ValueError(
                        "checkpoint contains local plasticity state but request disables it"
                    )
            else:
                if not isinstance(local_values, Mapping):
                    raise ValueError("checkpoint is missing local plasticity state")
                if local_values.get("engine_fingerprint") != expected_local_plasticity_fingerprint:
                    raise ValueError("local plasticity checkpoint configuration does not match")
                trace_value = local_values.get("hebbian_trace")
                if not torch.is_tensor(trace_value):
                    raise TypeError("hebbian_trace must be a tensor")
                trace = trace_value.to(device=device, dtype=dtype).contiguous()
                if trace.shape != plasticity.weights.shape:
                    raise ValueError("Hebbian trace shape must match synaptic weights")
                if not torch.isfinite(trace).all():
                    raise ValueError("Hebbian trace must be finite")
                local_state = LocalPlasticityState(
                    three_factor=plasticity,
                    hebbian_trace=trace,
                    engine_fingerprint=expected_local_plasticity_fingerprint,
                )
            return cls(
                neuron=LIFState(
                    voltage_mV=tensor("neuron_voltage_mV"),
                    refractory_remaining_ms=tensor("neuron_refractory_remaining_ms"),
                ),
                synapse=ConductanceState(
                    excitatory_nS=tensor("synapse_excitatory_nS"),
                    inhibitory_nS=tensor("synapse_inhibitory_nS"),
                ),
                plasticity=plasticity,
                pending_excitatory_nS=tensor("pending_excitatory_nS"),
                pending_inhibitory_nS=tensor("pending_inhibitory_nS"),
                logical_step=logical_step,
                config_fingerprint=fingerprint,
                local_plasticity=local_state,
            )
        except KeyError as exc:
            raise ValueError(
                f"missing three-factor population state field: {exc.args[0]}"
            ) from exc


@dataclass(frozen=True)
class ThreeFactorPopulationSimulationRequest:
    current_pA: torch.Tensor
    dt_ms: float
    connectivity: SparseConnectivity
    reward_modulators: torch.Tensor | None = None
    initial_weights_nS: torch.Tensor | None = None
    plasticity_parameters: ThreeFactorSTDPParameters | None = None
    conductance_parameters: ConductanceSynapseParameters | None = None
    neuron_parameters: LIFParameters | None = None
    initial_runtime_state: ThreeFactorPopulationRuntimeState | None = None
    local_plasticity_parameters: LocalPlasticityParameters | None = None

    def __post_init__(self) -> None:
        current = self.current_pA
        if current.ndim != 3:
            raise ValueError("current_pA must have shape [time, batch, neuron]")
        if min(current.shape) < 1:
            raise ValueError("time, batch, and neuron dimensions must be positive")
        if not current.is_floating_point():
            raise TypeError("current_pA must use a floating-point dtype")
        if not torch.isfinite(current).all():
            raise ValueError("current_pA must be finite")
        if isinstance(self.dt_ms, bool) or not isinstance(self.dt_ms, (int, float)):
            raise ValueError("dt_ms must be finite and positive")
        if not math.isfinite(self.dt_ms) or self.dt_ms <= 0:
            raise ValueError("dt_ms must be finite and positive")
        batch_size, neuron_count = current.shape[1:]
        graph = self.connectivity
        if graph.n_pre != neuron_count or graph.n_post != neuron_count:
            raise ValueError("recurrent connectivity dimensions must match neuron count")
        if graph.device != current.device or graph.dtype != current.dtype:
            raise ValueError("connectivity and current must share device and dtype")

        if self.reward_modulators is not None:
            rewards = self.reward_modulators
            if rewards.shape not in ((current.shape[0],), (current.shape[0], batch_size)):
                raise ValueError("reward_modulators must have shape [time] or [time, batch]")
            if not rewards.is_floating_point():
                raise TypeError("reward_modulators must use a floating-point dtype")
            if rewards.device != current.device or rewards.dtype != current.dtype:
                raise ValueError("reward_modulators must match current device and dtype")
            if not torch.isfinite(rewards).all():
                raise ValueError("reward_modulators must be finite")

        if self.initial_weights_nS is not None:
            valid = (
                (graph.edge_count,),
                (batch_size, graph.edge_count),
            )
            if self.initial_weights_nS.shape not in valid:
                raise ValueError("initial_weights_nS must have shape [edge] or [batch, edge]")
            if self.initial_weights_nS.device != current.device:
                raise ValueError("initial_weights_nS must share current device")
            if self.initial_weights_nS.dtype != current.dtype:
                raise ValueError("initial_weights_nS must share current dtype")
            if not torch.isfinite(self.initial_weights_nS).all():
                raise ValueError("initial_weights_nS must be finite")
        if self.initial_runtime_state is not None and self.initial_weights_nS is not None:
            raise ValueError("initial_weights_nS cannot be combined with initial_runtime_state")


@dataclass
class ThreeFactorPopulationSimulationResult:
    voltage_mV: torch.Tensor
    spikes: torch.Tensor
    synaptic_current_pA: torch.Tensor
    excitatory_current_pA: torch.Tensor
    inhibitory_current_pA: torch.Tensor
    weights_nS: torch.Tensor
    delta_weights_nS: torch.Tensor
    eligibility: torch.Tensor
    final_neuron_state: LIFState
    final_synapse_state: ConductanceState
    final_plasticity_state: ThreeFactorSTDPState
    final_runtime_state: ThreeFactorPopulationRuntimeState
    metadata: dict[str, object]
    final_local_plasticity_state: LocalPlasticityState | None = None


def _three_factor_population_fingerprint(
    request: ThreeFactorPopulationSimulationRequest,
    plasticity: ThreeFactorSTDP,
    local_plasticity: LocalPlasticityEngine | None = None,
) -> str:
    graph = request.connectivity
    config = {
        "schema": 1,
        "model": "lif-three-factor-recurrent-population-v1",
        "n_pre": graph.n_pre,
        "n_post": graph.n_post,
        "dt_ms": float(request.dt_ms),
        "neuron": asdict(request.neuron_parameters or LIFParameters()),
        "conductance": asdict(
            request.conductance_parameters or ConductanceSynapseParameters()
        ),
        "plasticity_fingerprint": plasticity.config_fingerprint,
        "event_delay_steps": 1,
    }
    # Preserve the exact pre-feature fingerprint for legacy checkpoints when
    # the optional local-plasticity integration is disabled.
    if local_plasticity is not None:
        config["local_plasticity_fingerprint"] = local_plasticity.config_fingerprint
    digest = hashlib.sha256(
        json.dumps(config, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")
    )
    for tensor in (graph.pre_indices, graph.post_indices, graph.is_inhibitory):
        canonical = tensor.detach().to(device="cpu").contiguous()
        digest.update(str(canonical.dtype).encode("ascii"))
        digest.update(canonical.numpy().tobytes())
    return digest.hexdigest()


class TorchThreeFactorRecurrentPopulationBackend:
    """Torch reference backend integrating LIF, conductance, and three-factor STDP."""

    def simulate(
        self, request: ThreeFactorPopulationSimulationRequest
    ) -> ThreeFactorPopulationSimulationResult:
        current = request.current_pA
        time_steps, batch_size, neuron_count = current.shape
        graph = request.connectivity
        plasticity = ThreeFactorSTDP(
            graph.pre_indices, graph.post_indices, request.plasticity_parameters
        )
        local_engine = (
            None
            if request.local_plasticity_parameters is None
            else LocalPlasticityEngine(plasticity, request.local_plasticity_parameters)
        )
        neuron = LIFNeuron(request.neuron_parameters)
        synapses = ConductanceSynapses(request.conductance_parameters)
        projector = SparseEventProjector(graph)
        config_fingerprint = _three_factor_population_fingerprint(
            request, plasticity, local_engine
        )

        if request.initial_runtime_state is None:
            initial_weights = (
                graph.weights_nS
                if request.initial_weights_nS is None
                else request.initial_weights_nS
            )
            local_state = (
                None
                if local_engine is None
                else local_engine.initial_state(
                    batch_size,
                    neuron_count,
                    neuron_count,
                    device=current.device,
                    dtype=current.dtype,
                    initial_weights=initial_weights,
                )
            )
            plasticity_state = (
                plasticity.initial_state(
                    batch_size,
                    neuron_count,
                    neuron_count,
                    device=current.device,
                    dtype=current.dtype,
                    initial_weights=initial_weights,
                )
                if local_state is None
                else local_state.three_factor
            )
            neuron_state = neuron.initial_state(
                batch_size * neuron_count,
                device=current.device,
                dtype=current.dtype,
            )
            synapse_state = synapses.initial_state(
                batch_size * neuron_count,
                device=current.device,
                dtype=current.dtype,
            )
            pending_exc = current.new_zeros((batch_size, neuron_count))
            pending_inh = current.new_zeros((batch_size, neuron_count))
            logical_step = 0
        else:
            restored = request.initial_runtime_state
            if restored.config_fingerprint != config_fingerprint:
                raise ValueError("restored state configuration does not match request")
            expected_population = batch_size * neuron_count
            population_tensors = (
                restored.neuron.voltage_mV,
                restored.neuron.refractory_remaining_ms,
                restored.synapse.excitatory_nS,
                restored.synapse.inhibitory_nS,
            )
            if any(t.shape != (expected_population,) for t in population_tensors):
                raise ValueError("restored neuron and synapse state must match batch*neuron count")
            if any(t.device != current.device or t.dtype != current.dtype for t in population_tensors):
                raise ValueError("restored neuron and synapse state must match current device and dtype")
            expected_traces = (
                (restored.plasticity.pre_trace, (batch_size, neuron_count)),
                (restored.plasticity.post_trace, (batch_size, neuron_count)),
                (restored.plasticity.eligibility, (batch_size, graph.edge_count)),
                (restored.plasticity.weights, (batch_size, graph.edge_count)),
            )
            if any(t.shape != shape for t, shape in expected_traces):
                raise ValueError("restored three-factor traces and weights do not match population")
            if any(
                t.device != current.device or t.dtype != current.dtype
                for t, _ in expected_traces
            ):
                raise ValueError("restored three-factor state must match current device and dtype")
            pending = (restored.pending_excitatory_nS, restored.pending_inhibitory_nS)
            if any(t.shape != (batch_size, neuron_count) for t in pending):
                raise ValueError("restored pending events must match [batch, neuron]")
            if any(t.device != current.device or t.dtype != current.dtype for t in pending):
                raise ValueError("restored pending events must match current device and dtype")
            if (local_engine is None) != (restored.local_plasticity is None):
                raise ValueError(
                    "restored local plasticity state must match request configuration"
                )
            local_state = restored.local_plasticity
            if local_state is not None:
                if local_state.engine_fingerprint != local_engine.config_fingerprint:
                    raise ValueError("restored local plasticity configuration does not match")
                if (
                    local_state.hebbian_trace.shape != restored.plasticity.weights.shape
                    or local_state.hebbian_trace.device != current.device
                    or local_state.hebbian_trace.dtype != current.dtype
                ):
                    raise ValueError("restored Hebbian trace must match population weights")
                if not torch.isfinite(local_state.hebbian_trace).all():
                    raise ValueError("restored Hebbian trace must be finite")
                local_state = LocalPlasticityState(
                    three_factor=restored.plasticity,
                    hebbian_trace=local_state.hebbian_trace,
                    engine_fingerprint=local_state.engine_fingerprint,
                )
            neuron_state = restored.neuron
            synapse_state = restored.synapse
            plasticity_state = restored.plasticity
            pending_exc, pending_inh = pending
            logical_step = restored.logical_step

        rewards = request.reward_modulators
        if rewards is None:
            rewards = current.new_zeros((time_steps,))
        voltage_steps: list[torch.Tensor] = []
        spike_steps: list[torch.Tensor] = []
        synaptic_steps: list[torch.Tensor] = []
        excitatory_steps: list[torch.Tensor] = []
        inhibitory_steps: list[torch.Tensor] = []
        weight_steps: list[torch.Tensor] = []
        delta_steps: list[torch.Tensor] = []
        eligibility_steps: list[torch.Tensor] = []

        for index, step_current in enumerate(current.unbind(0)):
            synaptic = synapses.step(
                neuron_state.voltage_mV,
                synapse_state,
                dt_ms=request.dt_ms,
                excitatory_events_nS=pending_exc.reshape(-1),
                inhibitory_events_nS=pending_inh.reshape(-1),
            )
            synapse_state = synaptic.state
            neuron_state, emitted_flat = neuron.step(
                step_current.reshape(-1) + synaptic.total_pA,
                neuron_state,
                dt_ms=request.dt_ms,
            )
            emitted = emitted_flat.reshape(batch_size, neuron_count)

            # Transmission uses the weights present at emission time. New
            # spikes are queued for the next integration step.
            projected = projector.project(emitted, weights_nS=plasticity_state.weights)
            pending_exc = projected.excitatory_nS
            pending_inh = projected.inhibitory_nS

            # Eligibility is updated from local spike timing before the
            # explicitly supplied third-factor signal is applied.
            signal = rewards[index]
            if local_engine is None:
                update = plasticity.step(
                    emitted, emitted, plasticity_state,
                    dt_ms=request.dt_ms, modulator=signal,
                )
                plasticity_state = update.state
                weight_delta = update.delta_weights
            else:
                local_update = local_engine.step(
                    emitted,
                    emitted,
                    local_state,
                    dt_ms=request.dt_ms,
                    modulator=signal,
                )
                local_state = local_update.state
                plasticity_state = local_state.three_factor
                weight_delta = local_update.delta_weights

            voltage_steps.append(neuron_state.voltage_mV.reshape(batch_size, neuron_count))
            spike_steps.append(emitted)
            synaptic_steps.append(synaptic.total_pA.reshape(batch_size, neuron_count))
            excitatory_steps.append(synaptic.excitatory_pA.reshape(batch_size, neuron_count))
            inhibitory_steps.append(synaptic.inhibitory_pA.reshape(batch_size, neuron_count))
            weight_steps.append(plasticity_state.weights)
            delta_steps.append(weight_delta)
            eligibility_steps.append(plasticity_state.eligibility)

        final_state = ThreeFactorPopulationRuntimeState(
            neuron=neuron_state,
            synapse=synapse_state,
            plasticity=plasticity_state,
            pending_excitatory_nS=pending_exc,
            pending_inhibitory_nS=pending_inh,
            logical_step=logical_step + time_steps,
            config_fingerprint=config_fingerprint,
            local_plasticity=local_state,
        )
        return ThreeFactorPopulationSimulationResult(
            voltage_mV=torch.stack(voltage_steps),
            spikes=torch.stack(spike_steps),
            synaptic_current_pA=torch.stack(synaptic_steps),
            excitatory_current_pA=torch.stack(excitatory_steps),
            inhibitory_current_pA=torch.stack(inhibitory_steps),
            weights_nS=torch.stack(weight_steps),
            delta_weights_nS=torch.stack(delta_steps),
            eligibility=torch.stack(eligibility_steps),
            final_neuron_state=neuron_state,
            final_synapse_state=synapse_state,
            final_plasticity_state=plasticity_state,
            final_runtime_state=final_state,
            final_local_plasticity_state=local_state,
            metadata={
                "backend": "torch-three-factor-recurrent-population-reference",
                "model": "lif",
                "plasticity": (
                    "three_factor_stdp+local_hebbian"
                    if local_engine is not None
                    else "three_factor_stdp"
                ),
                "local_plasticity_enabled": local_engine is not None,
                "time_steps": time_steps,
                "batch_size": batch_size,
                "neuron_count": neuron_count,
                "edge_count": graph.edge_count,
                "dt_ms": request.dt_ms,
                "event_delay_steps": 1,
                "initial_logical_step": logical_step,
                "final_logical_step": logical_step + time_steps,
                "reward_signal": "caller_supplied_time_indexed_modulator",
            },
        )
