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

from core.adaptive_dynamics import AdExNeuron, AdExState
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
        if self.initial_state is not None:
            expected = LIFState if self.model == "lif" else AdExState
            if not isinstance(self.initial_state, expected):
                raise TypeError(
                    f"{self.model} requires {expected.__name__} as initial_state"
                )


@dataclass
class SimulationResult:
    """Common output contract for a completed simulation."""

    model: NeuronModelName
    voltage_mV: torch.Tensor
    spikes: torch.Tensor
    final_state: NeuronState
    adaptation_pA: torch.Tensor | None
    metadata: dict[str, object]


@runtime_checkable
class NeuralSimulationBackend(Protocol):
    @property
    def capabilities(self) -> BackendCapabilities: ...

    def simulate(self, request: SimulationRequest) -> SimulationResult: ...


def _move_state(state: NeuronState | None, device: torch.device,
                dtype: torch.dtype) -> NeuronState | None:
    if state is None:
        return None
    if isinstance(state, LIFState):
        return LIFState(
            voltage_mV=state.voltage_mV.to(device=device, dtype=dtype),
            refractory_remaining_ms=state.refractory_remaining_ms.to(
                device=device, dtype=dtype
            ),
        )
    return AdExState(
        voltage_mV=state.voltage_mV.to(device=device, dtype=dtype),
        adaptation_pA=state.adaptation_pA.to(device=device, dtype=dtype),
    )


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
        if request.model == "lif":
            trace = LIFNeuron().simulate(
                current, dt_ms=request.dt_ms, initial_state=initial_state
            )
            adaptation = None
            final_state: NeuronState = trace.final_state
            voltage = trace.voltage_mV
            spikes = trace.spikes
        else:
            synaptic = request.synaptic_current_pA
            trace = AdExNeuron().simulate(
                current,
                dt_ms=request.dt_ms,
                initial_state=initial_state,
                synaptic_current_pA=synaptic,
                substeps=request.adex_substeps,
            )
            adaptation = trace.adaptation_pA
            final_state = trace.final_state
            voltage = trace.voltage_mV
            spikes = trace.spikes

        return SimulationResult(
            model=request.model,
            voltage_mV=voltage,
            spikes=spikes,
            final_state=final_state,
            adaptation_pA=adaptation,
            metadata={
                "backend": self.capabilities.name,
                "runtime": runtime_info(self.device).to_dict(),
                "dt_ms": request.dt_ms,
                "time_steps": int(current.shape[0]),
                "batch_size": 1 if current.ndim == 1 else int(current.shape[1]),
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
