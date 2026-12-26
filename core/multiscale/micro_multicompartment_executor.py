"""Micro-tier adapter for morphology-aware multi-compartment neurons.

The wrapped model is a reduced passive dendritic cable tree coupled to an
AdEx soma. It is not a full conductance-based biological reconstruction.
"""
from __future__ import annotations

from dataclasses import dataclass, fields
import hashlib
import json
import math

import torch

from core.adaptive_multiscale_runtime import TierExecutionContext, TierExecutionResult
from core.adaptive_resolution import ResolutionTier
from core.adaptive_dynamics import AdExParameters
from core.multicompartment import (
    DendriticNeuronState,
    MultiCompartmentDendriticNeuron,
    NeuronMorphology,
)


@dataclass(frozen=True)
class MicroSimulationRequest:
    """Input current trace [time, batch, compartments] and model definition."""

    injected_current_pA: torch.Tensor
    morphology: NeuronMorphology
    dt_ms: float
    soma_parameters: AdExParameters | None = None
    soma_substeps: int = 4

    def __post_init__(self) -> None:
        if not isinstance(self.injected_current_pA, torch.Tensor):
            raise TypeError("injected_current_pA must be a torch.Tensor")
        if self.injected_current_pA.ndim != 3:
            raise ValueError("injected_current_pA must have shape [time, batch, compartments]")
        if self.injected_current_pA.shape[0] < 1 or self.injected_current_pA.shape[1] < 1:
            raise ValueError("current trace must contain time steps and a non-empty batch")
        if not isinstance(self.morphology, NeuronMorphology):
            raise TypeError("morphology must be a NeuronMorphology")
        if isinstance(self.dt_ms, bool) or not isinstance(self.dt_ms, (int, float)):
            raise TypeError("dt_ms must be numeric")
        if not math.isfinite(float(self.dt_ms)) or self.dt_ms <= 0:
            raise ValueError("dt_ms must be finite and positive")
        if isinstance(self.soma_substeps, bool) or not isinstance(self.soma_substeps, int):
            raise TypeError("soma_substeps must be an integer")
        if self.soma_substeps < 1:
            raise ValueError("soma_substeps must be at least one")
        if self.soma_parameters is not None and not isinstance(
            self.soma_parameters, AdExParameters
        ):
            raise TypeError("soma_parameters must be AdExParameters or None")
        if self.injected_current_pA.shape[2] != len(self.morphology.compartments):
            raise ValueError("current compartment dimension does not match morphology")


@dataclass
class MicroRuntimeState:
    """Complete resumable state for one morphology-aware neuron population."""

    neuron_state: DendriticNeuronState
    logical_step: int
    config_fingerprint: str


@dataclass(frozen=True)
class MicroSimulationOutput:
    voltage_mV: torch.Tensor
    spikes: torch.Tensor
    adaptation_pA: torch.Tensor


def _fingerprint(request: MicroSimulationRequest) -> str:
    parameters = request.soma_parameters or AdExParameters()
    payload = {
        "model": "passive-dendrite-adex-soma-v1",
        "morphology_id": request.morphology.morphology_id,
        "compartments": [
            {
                "id": item.compartment_id,
                "capacitance_pF": float(item.capacitance_pF),
                "leak_conductance_nS": float(item.leak_conductance_nS),
                "resting_potential_mV": float(item.resting_potential_mV),
                "is_soma": item.is_soma,
            }
            for item in request.morphology.compartments
        ],
        "connections": [
            {
                "parent": item.parent_id,
                "child": item.child_id,
                "axial_conductance_nS": float(item.axial_conductance_nS),
            }
            for item in request.morphology.connections
        ],
        "soma_parameters": {
            item.name: getattr(parameters, item.name) for item in fields(parameters)
        },
        "dt_ms": float(request.dt_ms),
        "soma_substeps": request.soma_substeps,
    }
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(encoded).hexdigest()


class MicroMultiCompartmentTierExecutor:
    """Execute the existing multi-compartment AdEx model at MICRO resolution."""

    def execute(self, context: TierExecutionContext) -> TierExecutionResult:
        if context.tier != ResolutionTier.MICRO:
            raise ValueError("MicroMultiCompartmentTierExecutor only supports MICRO tier")
        if not isinstance(context.payload, MicroSimulationRequest):
            raise TypeError("MICRO payload must be a MicroSimulationRequest")

        request = context.payload
        fingerprint = _fingerprint(request)
        if context.config_fingerprint is not None and (
            context.config_fingerprint != fingerprint
        ):
            raise ValueError("MICRO context configuration fingerprint does not match request")

        if context.state is not None:
            if not isinstance(context.state, MicroRuntimeState):
                raise TypeError("MICRO runtime state must be MicroRuntimeState")
            if context.state.logical_step != context.logical_step:
                raise ValueError("MICRO runtime state logical_step does not match context")
            if context.state.config_fingerprint != fingerprint:
                raise ValueError("MICRO runtime state configuration fingerprint mismatch")
            initial_state = context.state.neuron_state
        else:
            if context.logical_step != 0:
                raise ValueError("MICRO cannot resume a nonzero logical_step without runtime state")
            initial_state = None

        neuron = MultiCompartmentDendriticNeuron(
            request.morphology, request.soma_parameters
        )
        trace = neuron.simulate(
            request.injected_current_pA,
            dt_ms=float(request.dt_ms),
            initial_state=initial_state,
            soma_substeps=request.soma_substeps,
        )
        next_state = MicroRuntimeState(
            neuron_state=trace.final_state,
            logical_step=context.logical_step + request.injected_current_pA.shape[0],
            config_fingerprint=fingerprint,
        )
        output = MicroSimulationOutput(
            voltage_mV=trace.voltage_mV,
            spikes=trace.spikes,
            adaptation_pA=trace.adaptation_pA,
        )
        return TierExecutionResult(
            output=output,
            state=next_state,
            logical_step=next_state.logical_step,
            config_fingerprint=fingerprint,
        )
