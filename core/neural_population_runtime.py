"""Resumable recurrent LIF population runtime with conductance and pair-STDP.

The runtime preserves one-step event propagation and exposes a portable logical
state so a simulation can pause, checkpoint, migrate devices, and resume.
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
from core.neuron_dynamics import LIFNeuron, LIFState
from core.sparse_connectivity import SparseConnectivity, SparseEventProjector
from core.synaptic_plasticity import PairSTDP, PairSTDPParameters, PairSTDPState


@dataclass
class PopulationRuntimeState:
    """Complete dynamic state required to resume the recurrent population.

    Connectivity topology and model parameters are immutable configuration and
    must be supplied separately. All tensors are logical state, not backend
    objects, and can be exported to a portable BrainStateSnapshot.
    """

    neuron: LIFState
    synapse: ConductanceState
    plasticity: PairSTDPState
    pending_excitatory_nS: torch.Tensor
    pending_inhibitory_nS: torch.Tensor
    logical_step: int = 0
    config_fingerprint: str = ""

    def to_sections(self) -> dict[str, Any]:
        """Export state tensors into a BrainStateSnapshot-compatible section."""
        return {
            "recurrent_population": {
                "logical_step": self.logical_step,
                "config_fingerprint": self.config_fingerprint,
                "neuron_voltage_mV": self.neuron.voltage_mV,
                "neuron_refractory_remaining_ms": self.neuron.refractory_remaining_ms,
                "synapse_excitatory_nS": self.synapse.excitatory_nS,
                "synapse_inhibitory_nS": self.synapse.inhibitory_nS,
                "stdp_pre_trace": self.plasticity.pre_trace,
                "stdp_post_trace": self.plasticity.post_trace,
                "stdp_weights_nS": self.plasticity.weights,
                "pending_excitatory_nS": self.pending_excitatory_nS,
                "pending_inhibitory_nS": self.pending_inhibitory_nS,
            }
        }

    @classmethod
    def from_sections(
        cls,
        sections: Mapping[str, Any],
        *,
        device: str | torch.device = "cpu",
        dtype: torch.dtype = torch.float32,
    ) -> "PopulationRuntimeState":
        """Restore a population state on the selected execution device."""
        try:
            values = sections["recurrent_population"]
            logical_step = values["logical_step"]
            if isinstance(logical_step, bool) or not isinstance(logical_step, int) or logical_step < 0:
                raise ValueError("recurrent population logical_step is invalid")

            def tensor(name: str, *, tensor_dtype: torch.dtype = dtype) -> torch.Tensor:
                value = values[name]
                if not torch.is_tensor(value):
                    raise TypeError(f"{name} must be a tensor")
                return value.to(device=device, dtype=tensor_dtype).contiguous()

            return cls(
                neuron=LIFState(
                    voltage_mV=tensor("neuron_voltage_mV"),
                    refractory_remaining_ms=tensor("neuron_refractory_remaining_ms"),
                ),
                synapse=ConductanceState(
                    excitatory_nS=tensor("synapse_excitatory_nS"),
                    inhibitory_nS=tensor("synapse_inhibitory_nS"),
                ),
                plasticity=PairSTDPState(
                    pre_trace=tensor("stdp_pre_trace"),
                    post_trace=tensor("stdp_post_trace"),
                    weights=tensor("stdp_weights_nS"),
                ),
                pending_excitatory_nS=tensor("pending_excitatory_nS"),
                pending_inhibitory_nS=tensor("pending_inhibitory_nS"),
                logical_step=logical_step,
                config_fingerprint=values["config_fingerprint"],
            )
        except KeyError as exc:
            raise ValueError(f"missing recurrent population state field: {exc.args[0]}") from exc


@dataclass(frozen=True)
class PopulationSimulationRequest:
    current_pA: torch.Tensor
    dt_ms: float
    connectivity: SparseConnectivity
    initial_weights_nS: torch.Tensor | None = None
    stdp_parameters: PairSTDPParameters | None = None
    conductance_parameters: ConductanceSynapseParameters | None = None
    initial_runtime_state: PopulationRuntimeState | None = None

    def __post_init__(self) -> None:
        if self.current_pA.ndim != 3:
            raise ValueError("current_pA must have shape [time, batch, neuron]")
        if min(self.current_pA.shape) < 1:
            raise ValueError("time, batch, and neuron dimensions must be positive")
        if not self.current_pA.is_floating_point():
            raise TypeError("current_pA must use a floating-point dtype")
        if not torch.isfinite(self.current_pA).all():
            raise ValueError("current_pA must be finite")
        if not math.isfinite(self.dt_ms) or self.dt_ms <= 0:
            raise ValueError("dt_ms must be finite and positive")
        neuron_count = self.current_pA.shape[2]
        if self.connectivity.n_pre != neuron_count or self.connectivity.n_post != neuron_count:
            raise ValueError("recurrent connectivity dimensions must match neuron count")
        if self.connectivity.device != self.current_pA.device:
            raise ValueError("connectivity and current must share a device")
        if self.connectivity.dtype != self.current_pA.dtype:
            raise ValueError("connectivity weights and current must share a dtype")
        if self.initial_weights_nS is not None:
            valid_shapes = (
                (self.connectivity.edge_count,),
                (self.current_pA.shape[1], self.connectivity.edge_count),
            )
            if self.initial_weights_nS.shape not in valid_shapes:
                raise ValueError("initial_weights_nS must have shape [edge] or [batch, edge]")
            if self.initial_weights_nS.device != self.current_pA.device:
                raise ValueError("initial_weights_nS must share current device")
            if self.initial_weights_nS.dtype != self.current_pA.dtype:
                raise ValueError("initial_weights_nS must share current dtype")
        if self.initial_runtime_state is not None and self.initial_weights_nS is not None:
            raise ValueError("initial_weights_nS cannot be combined with initial_runtime_state")


@dataclass
class PopulationSimulationResult:
    voltage_mV: torch.Tensor
    spikes: torch.Tensor
    synaptic_current_pA: torch.Tensor
    excitatory_current_pA: torch.Tensor
    inhibitory_current_pA: torch.Tensor
    weights_nS: torch.Tensor
    delta_weights_nS: torch.Tensor
    final_neuron_state: LIFState
    final_synapse_state: ConductanceState
    final_plasticity_state: PairSTDPState
    final_runtime_state: PopulationRuntimeState
    metadata: dict[str, object]


def _population_config_fingerprint(request: PopulationSimulationRequest) -> str:
    """Hash topology and dynamics configuration, excluding evolving runtime weights."""
    graph = request.connectivity
    digest = hashlib.sha256()
    config = {
        "schema": 1,
        "n_pre": graph.n_pre,
        "n_post": graph.n_post,
        "dt_ms": request.dt_ms,
        "stdp": asdict(request.stdp_parameters or PairSTDPParameters()),
        "conductance": asdict(request.conductance_parameters or ConductanceSynapseParameters()),
        "neuron_model": "lif-default-v1",
        "event_delay_steps": 1,
    }
    digest.update(json.dumps(config, sort_keys=True, separators=(",", ":")).encode("utf-8"))
    for tensor in (graph.pre_indices, graph.post_indices, graph.is_inhibitory):
        canonical = tensor.detach().to(device="cpu").contiguous()
        digest.update(str(canonical.dtype).encode("ascii"))
        digest.update(canonical.numpy().tobytes())
    return digest.hexdigest()


class TorchRecurrentPopulationBackend:
    """Reference recurrent population backend for homogeneous LIF neurons."""

    def simulate(self, request: PopulationSimulationRequest) -> PopulationSimulationResult:
        current = request.current_pA
        time_steps, batch_size, neuron_count = current.shape
        graph = request.connectivity

        stdp = PairSTDP(graph.pre_indices, graph.post_indices, request.stdp_parameters)
        neuron = LIFNeuron()
        synapses = ConductanceSynapses(request.conductance_parameters)
        projector = SparseEventProjector(graph)
        config_fingerprint = _population_config_fingerprint(request)

        if request.initial_runtime_state is None:
            plasticity_state = stdp.initial_state(
                batch_size,
                neuron_count,
                neuron_count,
                device=current.device,
                dtype=current.dtype,
                initial_weights=(
                    graph.weights_nS
                    if request.initial_weights_nS is None
                    else request.initial_weights_nS
                ),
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
            if not restored.config_fingerprint:
                raise ValueError("restored state is missing its configuration fingerprint")
            if restored.config_fingerprint != config_fingerprint:
                raise ValueError("restored state configuration does not match request")
            expected_population = batch_size * neuron_count
            tensors = (
                restored.neuron.voltage_mV,
                restored.neuron.refractory_remaining_ms,
                restored.synapse.excitatory_nS,
                restored.synapse.inhibitory_nS,
            )
            if any(t.shape != (expected_population,) for t in tensors):
                raise ValueError("restored neuron and synapse state must match batch*neuron count")
            if any(t.device != current.device or t.dtype != current.dtype for t in tensors):
                raise ValueError("restored neuron and synapse state must match current device and dtype")
            if restored.plasticity.pre_trace.shape != (batch_size, neuron_count):
                raise ValueError("restored STDP pre_trace shape does not match population")
            if restored.plasticity.post_trace.shape != (batch_size, neuron_count):
                raise ValueError("restored STDP post_trace shape does not match population")
            if restored.plasticity.weights.shape != (batch_size, graph.edge_count):
                raise ValueError("restored STDP weights shape does not match batch and graph")
            plasticity_tensors = (
                restored.plasticity.pre_trace,
                restored.plasticity.post_trace,
                restored.plasticity.weights,
            )
            if any(t.device != current.device or t.dtype != current.dtype for t in plasticity_tensors):
                raise ValueError("restored STDP state must match current device and dtype")
            if restored.pending_excitatory_nS.shape != (batch_size, neuron_count):
                raise ValueError("pending excitatory events must match [batch, neuron]")
            if restored.pending_inhibitory_nS.shape != (batch_size, neuron_count):
                raise ValueError("pending inhibitory events must match [batch, neuron]")
            if any(
                t.device != current.device or t.dtype != current.dtype
                for t in (restored.pending_excitatory_nS, restored.pending_inhibitory_nS)
            ):
                raise ValueError("pending events must match current device and dtype")
            neuron_state = restored.neuron
            synapse_state = restored.synapse
            plasticity_state = restored.plasticity
            pending_exc = restored.pending_excitatory_nS
            pending_inh = restored.pending_inhibitory_nS
            logical_step = restored.logical_step

        voltage_steps: list[torch.Tensor] = []
        spike_steps: list[torch.Tensor] = []
        synaptic_steps: list[torch.Tensor] = []
        excitatory_steps: list[torch.Tensor] = []
        inhibitory_steps: list[torch.Tensor] = []
        weight_steps: list[torch.Tensor] = []
        delta_steps: list[torch.Tensor] = []

        for step_current in current.unbind(0):
            synaptic = synapses.step(
                neuron_state.voltage_mV,
                synapse_state,
                dt_ms=request.dt_ms,
                excitatory_events_nS=pending_exc.reshape(-1),
                inhibitory_events_nS=pending_inh.reshape(-1),
            )
            synapse_state = synaptic.state
            total_current = step_current.reshape(-1) + synaptic.total_pA
            neuron_state, emitted_flat = neuron.step(
                total_current, neuron_state, dt_ms=request.dt_ms
            )
            emitted = emitted_flat.reshape(batch_size, neuron_count)

            # Spikes emitted now are queued for the next integration step.
            projected = projector.project(emitted, weights_nS=plasticity_state.weights)
            pending_exc = projected.excitatory_nS
            pending_inh = projected.inhibitory_nS

            # Pair-STDP updates after transmission, affecting subsequent spikes.
            plasticity_state, delta = stdp.step(
                emitted, emitted, plasticity_state, dt_ms=request.dt_ms
            )

            voltage_steps.append(neuron_state.voltage_mV.reshape(batch_size, neuron_count))
            spike_steps.append(emitted)
            synaptic_steps.append(synaptic.total_pA.reshape(batch_size, neuron_count))
            excitatory_steps.append(synaptic.excitatory_pA.reshape(batch_size, neuron_count))
            inhibitory_steps.append(synaptic.inhibitory_pA.reshape(batch_size, neuron_count))
            weight_steps.append(plasticity_state.weights)
            delta_steps.append(delta)

        final_runtime_state = PopulationRuntimeState(
            neuron=neuron_state,
            synapse=synapse_state,
            plasticity=plasticity_state,
            pending_excitatory_nS=pending_exc,
            pending_inhibitory_nS=pending_inh,
            logical_step=logical_step + time_steps,
            config_fingerprint=config_fingerprint,
        )
        return PopulationSimulationResult(
            voltage_mV=torch.stack(voltage_steps),
            spikes=torch.stack(spike_steps),
            synaptic_current_pA=torch.stack(synaptic_steps),
            excitatory_current_pA=torch.stack(excitatory_steps),
            inhibitory_current_pA=torch.stack(inhibitory_steps),
            weights_nS=torch.stack(weight_steps),
            delta_weights_nS=torch.stack(delta_steps),
            final_neuron_state=neuron_state,
            final_synapse_state=synapse_state,
            final_plasticity_state=plasticity_state,
            final_runtime_state=final_runtime_state,
            metadata={
                "backend": "torch-recurrent-population-reference",
                "model": "lif",
                "time_steps": time_steps,
                "batch_size": batch_size,
                "neuron_count": neuron_count,
                "edge_count": graph.edge_count,
                "dt_ms": request.dt_ms,
                "event_delay_steps": 1,
                "plasticity": "pair_stdp",
                "initial_logical_step": logical_step,
                "final_logical_step": logical_step + time_steps,
            },
        )
