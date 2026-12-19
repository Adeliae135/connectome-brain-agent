"""Recurrent LIF population runtime with conductance and pair-STDP feedback.

This is a correctness-oriented PyTorch reference. It deliberately keeps sparse
projection, conductance dynamics, neuron integration, and plasticity as separate
components with explicit one-step event propagation.
"""
from __future__ import annotations

from dataclasses import dataclass
import math

import torch

from core.adaptive_dynamics import ConductanceState, ConductanceSynapseParameters, ConductanceSynapses
from core.neuron_dynamics import LIFNeuron, LIFState
from core.sparse_connectivity import SparseConnectivity, SparseEventProjector
from core.synaptic_plasticity import PairSTDP, PairSTDPParameters, PairSTDPState


@dataclass(frozen=True)
class PopulationSimulationRequest:
    current_pA: torch.Tensor
    dt_ms: float
    connectivity: SparseConnectivity
    initial_weights_nS: torch.Tensor | None = None
    stdp_parameters: PairSTDPParameters | None = None
    conductance_parameters: ConductanceSynapseParameters | None = None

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
    metadata: dict[str, object]


class TorchRecurrentPopulationBackend:
    """Reference recurrent population backend for homogeneous LIF neurons."""

    def simulate(self, request: PopulationSimulationRequest) -> PopulationSimulationResult:
        current = request.current_pA
        time_steps, batch_size, neuron_count = current.shape
        graph = request.connectivity

        stdp = PairSTDP(
            graph.pre_indices,
            graph.post_indices,
            request.stdp_parameters,
        )
        plasticity_state = stdp.initial_state(
            batch_size,
            neuron_count,
            neuron_count,
            device=current.device,
            dtype=current.dtype,
            initial_weights=(\n                graph.weights_nS\n                if request.initial_weights_nS is None\n                else request.initial_weights_nS\n            ),
        )
        projector = SparseEventProjector(graph)
        neuron = LIFNeuron()
        neuron_state = neuron.initial_state(
            batch_size * neuron_count,
            device=current.device,
            dtype=current.dtype,
        )
        synapses = ConductanceSynapses(request.conductance_parameters)
        synapse_state = synapses.initial_state(
            batch_size * neuron_count,
            device=current.device,
            dtype=current.dtype,
        )

        pending_exc = current.new_zeros((batch_size, neuron_count))
        pending_inh = current.new_zeros((batch_size, neuron_count))
        voltage_steps: list[torch.Tensor] = []
        spike_steps: list[torch.Tensor] = []
        synaptic_steps: list[torch.Tensor] = []
        excitatory_steps: list[torch.Tensor] = []
        inhibitory_steps: list[torch.Tensor] = []
        weight_steps: list[torch.Tensor] = []
        delta_steps: list[torch.Tensor] = []

        for step_current in current.unbind(0):
            flat_voltage = neuron_state.voltage_mV
            synaptic = synapses.step(
                flat_voltage,
                synapse_state,
                dt_ms=request.dt_ms,
                excitatory_events_nS=pending_exc.reshape(-1),
                inhibitory_events_nS=pending_inh.reshape(-1),
            )
            synapse_state = synaptic.state
            total_current = step_current.reshape(-1) + synaptic.total_pA
            neuron_state, emitted_flat = neuron.step(
                total_current,
                neuron_state,
                dt_ms=request.dt_ms,
            )
            emitted = emitted_flat.reshape(batch_size, neuron_count)

            # Spikes emitted now are queued for the next integration step.
            projected = projector.project(emitted, weights_nS=plasticity_state.weights)
            pending_exc = projected.excitatory_nS
            pending_inh = projected.inhibitory_nS

            # Pair-STDP updates after transmission, affecting subsequent spikes.
            plasticity_state, delta = stdp.step(
                emitted,
                emitted,
                plasticity_state,
                dt_ms=request.dt_ms,
            )

            voltage_steps.append(neuron_state.voltage_mV.reshape(batch_size, neuron_count))
            spike_steps.append(emitted)
            synaptic_steps.append(synaptic.total_pA.reshape(batch_size, neuron_count))
            excitatory_steps.append(synaptic.excitatory_pA.reshape(batch_size, neuron_count))
            inhibitory_steps.append(synaptic.inhibitory_pA.reshape(batch_size, neuron_count))
            weight_steps.append(plasticity_state.weights)
            delta_steps.append(delta)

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
            },
        )
