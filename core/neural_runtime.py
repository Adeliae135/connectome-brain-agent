"""Backend-neutral neural simulation contracts and PyTorch reference adapter.

The reference adapter deliberately wraps the existing LIF and AdEx models.
It is a correctness baseline, not a claim that PyTorch is the fastest engine.
Optional simulator packages are not imported by this module.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Literal, Protocol, runtime_checkable

import torch

from core.adaptive_dynamics import (
    AdExNeuron,
    AdExState,
    ConductanceState,
    ConductanceSynapseParameters,
    ConductanceSynapses,
)
from core.neuron_dynamics import LIFNeuron, LIFState
from core.runtime import runtime_info, select_device

NeuronModelName = Literal["lif", "adex"]
NeuronState = LIFState | AdExState


@dataclass(frozen=True)
class BackendCapabilities:
    """Declared features of one simulation backend."""

    name: str
    supported_models: tuple[NeuronModelName, ...]
    supported_devices: tuple[str, ...]
    supports_batching: bool = True
    supports_reproducible_execution: bool = True


@dataclass(frozen=True)
class SimulationRequest:
    """One deterministic simulation workload.

    current_pA has shape [time] or [time, batch]. For AdEx,
    synaptic_current_pA may provide an additional current trace of the same
    shape. Conductance-based synapses remain a separate model component until
    their event/delay semantics are included in this common contract.
    """

    model: NeuronModelName
    current_pA: torch.Tensor
    dt_ms: float
    initial_state: NeuronState | None = None
    synaptic_current_pA: torch.Tensor | None = None
    excitatory_events_nS: torch.Tensor | None = None
    inhibitory_events_nS: torch.Tensor | None = None
    initial_synapse_state: ConductanceState | None = None
    conductance_parameters: ConductanceSynapseParameters | None = None
    adex_substeps: int = 4

    def __post_init__(self) -> None:
        if self.model not in ("lif", "adex"):
            raise ValueError(f"Unsupported neuron model: {self.model!r}")
        if self.current_pA.ndim not in (1, 2):
            raise ValueError("current_pA must have shape [time] or [time, batch]")
        if self.current_pA.shape[0] < 1:
            raise ValueError("current_pA must contain at least one time step")
        if self.current_pA.ndim == 2 and self.current_pA.shape[1] < 1:
            raise ValueError("current_pA batch dimension must be positive")
        if not self.current_pA.is_floating_point():
            raise TypeError("current_pA must use a floating-point dtype")
        if not math.isfinite(self.dt_ms) or self.dt_ms <= 0:
            raise ValueError("dt_ms must be finite and positive")
        if self.adex_substeps < 1:
            raise ValueError("adex_substeps must be at least 1")
        if self.synaptic_current_pA is not None:
            if self.model != "adex":
                raise ValueError("synaptic_current_pA is currently supported only for AdEx")
            if self.synaptic_current_pA.shape != self.current_pA.shape:
                raise ValueError("synaptic_current_pA must match current_pA shape")
            if self.synaptic_current_pA.device != self.current_pA.device:
                raise ValueError("current and synaptic current must share a device")
            if self.synaptic_current_pA.dtype != self.current_pA.dtype:
                raise ValueError("current and synaptic current must share a dtype")
        event_shape = self.current_pA.shape
        for name, events in (
            ("excitatory_events_nS", self.excitatory_events_nS),
            ("inhibitory_events_nS", self.inhibitory_events_nS),
        ):
            if events is not None:
                if events.shape != event_shape:
                    raise ValueError(f"{name} must match current_pA shape")
                if events.device != self.current_pA.device or events.dtype != self.current_pA.dtype:
                    raise ValueError(f"{name} must match current_pA device and dtype")
                if not events.is_floating_point():
                    raise TypeError(f"{name} must use a floating-point dtype")
        has_conductance_events = (
            self.excitatory_events_nS is not None
            or self.inhibitory_events_nS is not None
        )
        if has_conductance_events and self.synaptic_current_pA is not None:
            raise ValueError(
                "use either current-based synaptic_current_pA or conductance events, not both"
            )
        if self.initial_synapse_state is not None and not has_conductance_events:
            raise ValueError("initial_synapse_state requires conductance event input")
        if self.initial_state is not None:
            expected = LIFState if self.model == "lif" else AdExState
            if not isinstance(self.initial_state, expected):
                raise TypeError(
                    f"{self.model} requires {expected.__name__} as initial_state"
                )
        if self.initial_synapse_state is not None:
            for name, tensor in (
                ("excitatory conductance", self.initial_synapse_state.excitatory_nS),
                ("inhibitory conductance", self.initial_synapse_state.inhibitory_nS),
            ):
                if tensor.ndim != 1:
                    raise ValueError(f"{name} state must have shape [batch]")
                if tensor.device != self.current_pA.device or tensor.dtype != self.current_pA.dtype:
                    raise ValueError(f"{name} state must match current device and dtype")


@dataclass
class SimulationResult:
    """Common output contract for a completed simulation."""

    model: NeuronModelName
    voltage_mV: torch.Tensor
    spikes: torch.Tensor
    final_state: NeuronState
    adaptation_pA: torch.Tensor | None
    synaptic_current_pA: torch.Tensor | None
    excitatory_current_pA: torch.Tensor | None
    inhibitory_current_pA: torch.Tensor | None
    final_synapse_state: ConductanceState | None
    metadata: dict[str, object]


@runtime_checkable
class NeuralSimulationBackend(Protocol):
    @property
    def capabilities(self) -> BackendCapabilities: ...

    def simulate(self, request: SimulationRequest) -> SimulationResult: ...


class TorchReferenceBackend:
    """Portable adapter around the repository's existing PyTorch models."""

    def __init__(self, device: str | torch.device | None = None) -> None:
        self.device = select_device(device)

    @property
    def capabilities(self) -> BackendCapabilities:
        return BackendCapabilities(
            name="torch-reference",
            supported_models=("lif", "adex"),
            supported_devices=("cpu", "cuda", "mps"),
            supports_batching=True,
            supports_reproducible_execution=True,
        )

    def simulate(self, request: SimulationRequest) -> SimulationResult:
        if request.model not in self.capabilities.supported_models:
            raise NotImplementedError(
                f"{self.capabilities.name} does not support {request.model}"
            )
        if request.current_pA.device != self.device:
            raise ValueError(
                f"request tensors must already be on backend device {self.device}; "
                "move inputs explicitly to keep transfer costs visible"
            )
        current = request.current_pA
        initial_state = request.initial_state
        if initial_state is not None:
            state_tensors = (
                (initial_state.voltage_mV, initial_state.refractory_remaining_ms)
                if isinstance(initial_state, LIFState)
                else (initial_state.voltage_mV, initial_state.adaptation_pA)
            )
            if any(t.device != self.device or t.dtype != current.dtype for t in state_tensors):
                raise ValueError("initial state must match backend device and input dtype")
        has_conductance_events = (
            request.excitatory_events_nS is not None
            or request.inhibitory_events_nS is not None
        )
        synaptic_trace = None
        excitatory_trace = None
        inhibitory_trace = None
        final_synapse_state = None

        if not has_conductance_events and request.model == "lif":
            trace = LIFNeuron().simulate(
                current, dt_ms=request.dt_ms, initial_state=initial_state
            )
            adaptation = None
            final_state: NeuronState = trace.final_state
            voltage = trace.voltage_mV
            spikes = trace.spikes
        elif not has_conductance_events and request.model == "adex":
            trace = AdExNeuron().simulate(
                current,
                dt_ms=request.dt_ms,
                initial_state=initial_state,
                synaptic_current_pA=request.synaptic_current_pA,
                substeps=request.adex_substeps,
            )
            adaptation = trace.adaptation_pA
            final_state = trace.final_state
            voltage = trace.voltage_mV
            spikes = trace.spikes
        else:
            squeeze_batch = current.ndim == 1
            currents = current.unsqueeze(-1) if squeeze_batch else current
            batch_size = int(currents.shape[1])
            events_exc = request.excitatory_events_nS
            events_inh = request.inhibitory_events_nS
            if events_exc is None:
                events_exc = torch.zeros_like(current)
            if events_inh is None:
                events_inh = torch.zeros_like(current)
            if squeeze_batch:
                events_exc = events_exc.unsqueeze(-1)
                events_inh = events_inh.unsqueeze(-1)

            synapse_model = ConductanceSynapses(request.conductance_parameters)
            synapse_state = request.initial_synapse_state
            if synapse_state is None:
                synapse_state = synapse_model.initial_state(
                    batch_size, device=self.device, dtype=current.dtype
                )
            if (
                synapse_state.excitatory_nS.shape != (batch_size,)
                or synapse_state.inhibitory_nS.shape != (batch_size,)
            ):
                raise ValueError("initial synapse state must match simulation batch size")

            neuron_state = initial_state
            if request.model == "lif":
                neuron_model = LIFNeuron()
                if neuron_state is None:
                    neuron_state = neuron_model.initial_state(
                        batch_size, device=self.device, dtype=current.dtype
                    )
            else:
                neuron_model = AdExNeuron()
                if neuron_state is None:
                    neuron_state = neuron_model.initial_state(
                        batch_size, device=self.device, dtype=current.dtype
                    )

            voltages = []
            spike_steps = []
            synaptic_steps = []
            excitatory_steps = []
            inhibitory_steps = []
            adaptation_steps = []
            for index, external_current in enumerate(currents.unbind(dim=0)):
                synaptic = synapse_model.step(
                    neuron_state.voltage_mV,
                    synapse_state,
                    dt_ms=request.dt_ms,
                    excitatory_events_nS=events_exc[index],
                    inhibitory_events_nS=events_inh[index],
                )
                synapse_state = synaptic.state
                total_current = external_current + synaptic.total_pA
                if request.model == "lif":
                    neuron_state, emitted = neuron_model.step(
                        total_current, neuron_state, dt_ms=request.dt_ms
                    )
                else:
                    neuron_state, emitted = neuron_model.step(
                        total_current,
                        neuron_state,
                        dt_ms=request.dt_ms,
                        substeps=request.adex_substeps,
                    )
                    adaptation_steps.append(neuron_state.adaptation_pA)
                voltages.append(neuron_state.voltage_mV)
                spike_steps.append(emitted)
                synaptic_steps.append(synaptic.total_pA)
                excitatory_steps.append(synaptic.excitatory_pA)
                inhibitory_steps.append(synaptic.inhibitory_pA)

            voltage = torch.stack(voltages)
            spikes = torch.stack(spike_steps)
            synaptic_trace = torch.stack(synaptic_steps)
            excitatory_trace = torch.stack(excitatory_steps)
            inhibitory_trace = torch.stack(inhibitory_steps)
            if request.model == "adex":
                adaptation = torch.stack(adaptation_steps)
                final_state = neuron_state
            else:
                adaptation = None
                final_state = neuron_state
            final_synapse_state = synapse_state
            if squeeze_batch:
                voltage = voltage.squeeze(-1)
                spikes = spikes.squeeze(-1)
                synaptic_trace = synaptic_trace.squeeze(-1)
                excitatory_trace = excitatory_trace.squeeze(-1)
                inhibitory_trace = inhibitory_trace.squeeze(-1)
                if adaptation is not None:
                    adaptation = adaptation.squeeze(-1)


        return SimulationResult(
            model=request.model,
            voltage_mV=voltage,
            spikes=spikes,
            final_state=final_state,
            adaptation_pA=adaptation,
            synaptic_current_pA=synaptic_trace,
            excitatory_current_pA=excitatory_trace,
            inhibitory_current_pA=inhibitory_trace,
            final_synapse_state=final_synapse_state,
            metadata={
                "backend": self.capabilities.name,
                "runtime": runtime_info(self.device).to_dict(),
                "dt_ms": request.dt_ms,
                "time_steps": int(current.shape[0]),
                "batch_size": 1 if current.ndim == 1 else int(current.shape[1]),
                "conductance_synapses": has_conductance_events,
            },
        )


class NeuralRuntime:
    """Explicit backend registry; never silently changes backend semantics."""

    def __init__(self) -> None:
        self._backends: dict[str, NeuralSimulationBackend] = {}

    def register(self, backend: NeuralSimulationBackend) -> None:
        name = backend.capabilities.name
        if not name:
            raise ValueError("backend name must not be empty")
        if name in self._backends:
            raise ValueError(f"backend {name!r} is already registered")
        self._backends[name] = backend

    def available_backends(self) -> tuple[str, ...]:
        return tuple(sorted(self._backends))

    def capabilities(self, backend_name: str) -> BackendCapabilities:
        try:
            return self._backends[backend_name].capabilities
        except KeyError as exc:
            raise KeyError(f"Unknown neural backend: {backend_name}") from exc

    def simulate(
        self, request: SimulationRequest, *, backend_name: str
    ) -> SimulationResult:
        try:
            backend = self._backends[backend_name]
        except KeyError as exc:
            raise KeyError(f"Unknown neural backend: {backend_name}") from exc
        capabilities = backend.capabilities
        if request.model not in capabilities.supported_models:
            raise NotImplementedError(
                f"Backend {backend_name!r} does not support model {request.model!r}"
            )
        return backend.simulate(request)


def create_reference_runtime(
    device: str | torch.device | None = None,
) -> NeuralRuntime:
    """Create a runtime containing only the portable PyTorch reference."""
    runtime = NeuralRuntime()
    runtime.register(TorchReferenceBackend(device=device))
    return runtime
