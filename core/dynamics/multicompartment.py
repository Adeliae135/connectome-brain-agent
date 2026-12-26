"""Morphology-aware dendritic compartments coupled to an AdEx soma.

This is a reduced multi-compartment engineering model: dendritic branches are
passive cable compartments and the soma uses the existing AdEx point-neuron
model. It is not a reconstructed cell or a full Hodgkin-Huxley model.
"""
from __future__ import annotations

from dataclasses import dataclass
import math

import torch

from core.adaptive_dynamics import AdExNeuron, AdExParameters, AdExState


class MorphologyError(ValueError):
    """Raised for invalid morphology or multi-compartment state."""


@dataclass(frozen=True)
class MorphologyCompartment:
    compartment_id: str
    capacitance_pF: float
    leak_conductance_nS: float
    resting_potential_mV: float = -65.0
    is_soma: bool = False

    def __post_init__(self) -> None:
        if not isinstance(self.compartment_id, str) or not self.compartment_id.strip():
            raise MorphologyError("compartment_id must be a non-empty string")
        for name in ("capacitance_pF", "leak_conductance_nS"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(float(value)) or value <= 0:
                raise MorphologyError(f"{name} must be finite and positive")
        if isinstance(self.resting_potential_mV, bool) or not isinstance(
            self.resting_potential_mV, (int, float)
        ) or not math.isfinite(float(self.resting_potential_mV)):
            raise MorphologyError("resting_potential_mV must be finite")


@dataclass(frozen=True)
class MorphologyConnection:
    parent_id: str
    child_id: str
    axial_conductance_nS: float

    def __post_init__(self) -> None:
        for name in ("parent_id", "child_id"):
            value = getattr(self, name)
            if not isinstance(value, str) or not value.strip():
                raise MorphologyError(f"{name} must be a non-empty string")
        value = self.axial_conductance_nS
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(float(value)) or value <= 0:
            raise MorphologyError("axial_conductance_nS must be finite and positive")
        if self.parent_id == self.child_id:
            raise MorphologyError("a compartment cannot connect to itself")


@dataclass(frozen=True)
class NeuronMorphology:
    morphology_id: str
    compartments: tuple[MorphologyCompartment, ...]
    connections: tuple[MorphologyConnection, ...]

    def __post_init__(self) -> None:
        if not isinstance(self.morphology_id, str) or not self.morphology_id.strip():
            raise MorphologyError("morphology_id must be a non-empty string")
        if not isinstance(self.compartments, tuple) or not self.compartments:
            raise MorphologyError("compartments must be a non-empty tuple")
        if not isinstance(self.connections, tuple):
            raise MorphologyError("connections must be a tuple")
        if any(not isinstance(x, MorphologyCompartment) for x in self.compartments):
            raise MorphologyError("compartments contains an invalid record")
        if any(not isinstance(x, MorphologyConnection) for x in self.connections):
            raise MorphologyError("connections contains an invalid record")

        ids = [x.compartment_id for x in self.compartments]
        if len(ids) != len(set(ids)):
            raise MorphologyError("compartment IDs must be unique")
        soma_ids = [x.compartment_id for x in self.compartments if x.is_soma]
        if len(soma_ids) != 1:
            raise MorphologyError("morphology must contain exactly one soma")
        index = set(ids)
        parent: dict[str, str] = {item: item for item in ids}

        def root(item: str) -> str:
            while parent[item] != item:
                parent[item] = parent[parent[item]]
                item = parent[item]
            return item

        seen_edges: set[frozenset[str]] = set()
        for edge in self.connections:
            if edge.parent_id not in index or edge.child_id not in index:
                raise MorphologyError("connection references an unknown compartment")
            key = frozenset((edge.parent_id, edge.child_id))
            if key in seen_edges:
                raise MorphologyError("duplicate compartment connection")
            seen_edges.add(key)
            left, right = root(edge.parent_id), root(edge.child_id)
            if left == right:
                raise MorphologyError("morphology connections must be acyclic")
            parent[left] = right
        if len(self.connections) != len(self.compartments) - 1:
            raise MorphologyError("morphology must be a connected tree")
        if len({root(item) for item in ids}) != 1:
            raise MorphologyError("morphology must be connected")

    @property
    def soma_index(self) -> int:
        return next(i for i, item in enumerate(self.compartments) if item.is_soma)

    @property
    def compartment_index(self) -> dict[str, int]:
        return {item.compartment_id: i for i, item in enumerate(self.compartments)}


@dataclass
class DendriticNeuronState:
    voltage_mV: torch.Tensor
    adaptation_pA: torch.Tensor


@dataclass
class DendriticNeuronTrace:
    voltage_mV: torch.Tensor
    spikes: torch.Tensor
    adaptation_pA: torch.Tensor
    final_state: DendriticNeuronState


class MultiCompartmentDendriticNeuron:
    """Passive dendritic cable tree coupled to an active AdEx soma.

    Axial currents are calculated from the old compartment voltages. Dendritic
    compartments then take one explicit-Euler step, while the soma delegates
    to AdExNeuron with its configured numerical substeps. This operator split
    is intentional and must be validated against smaller time steps.
    """

    def __init__(
        self,
        morphology: NeuronMorphology,
        soma_parameters: AdExParameters | None = None,
        *,
        stability_safety_factor: float = 0.5,
    ) -> None:
        if not isinstance(morphology, NeuronMorphology):
            raise TypeError("morphology must be a NeuronMorphology")
        if isinstance(stability_safety_factor, bool) or not isinstance(
            stability_safety_factor, (int, float)
        ) or not 0 < stability_safety_factor <= 1:
            raise MorphologyError("stability_safety_factor must be in (0, 1]")
        self.morphology = morphology
        self.soma_parameters = soma_parameters or AdExParameters()
        self.soma = AdExNeuron(self.soma_parameters)
        self.stability_safety_factor = float(stability_safety_factor)
        soma = morphology.compartments[morphology.soma_index]
        expected = (
            ("capacitance_pF", self.soma_parameters.capacitance_pF),
            ("leak_conductance_nS", self.soma_parameters.leak_conductance_nS),
            ("resting_potential_mV", self.soma_parameters.resting_potential_mV),
        )
        for name, value in expected:
            if not math.isclose(float(getattr(soma, name)), float(value), rel_tol=1e-6, abs_tol=1e-6):
                raise MorphologyError(f"soma morphology {name} must match AdEx soma parameters")

        self._index = morphology.compartment_index
        self._capacitance = torch.tensor(
            [x.capacitance_pF for x in morphology.compartments], dtype=torch.float64
        )
        self._leak = torch.tensor(
            [x.leak_conductance_nS for x in morphology.compartments], dtype=torch.float64
        )
        self._rest = torch.tensor(
            [x.resting_potential_mV for x in morphology.compartments], dtype=torch.float64
        )
        self._soma_mask = torch.tensor(
            [x.is_soma for x in morphology.compartments], dtype=torch.bool
        )
        self._edges = tuple(
            (self._index[x.parent_id], self._index[x.child_id], float(x.axial_conductance_nS))
            for x in morphology.connections
        )
        axial_sum = [0.0] * len(morphology.compartments)
        for left, right, conductance in self._edges:
            axial_sum[left] += conductance
            axial_sum[right] += conductance
        limits = [
            float(comp.capacitance_pF) / (float(comp.leak_conductance_nS) + axial_sum[i])
            for i, comp in enumerate(morphology.compartments)
            if not comp.is_soma
        ]
        self.max_stable_dt_ms = (
            min(limits) * self.stability_safety_factor if limits else math.inf
        )

    def initial_state(
        self,
        batch_size: int,
        *,
        device: str | torch.device = "cpu",
        dtype: torch.dtype = torch.float32,
        initial_voltage_mV: float | None = None,
        initial_adaptation_pA: float = 0.0,
    ) -> DendriticNeuronState:
        if isinstance(batch_size, bool) or not isinstance(batch_size, int) or batch_size < 1:
            raise MorphologyError("batch_size must be a positive integer")
        if not dtype.is_floating_point:
            raise MorphologyError("dtype must be floating-point")
        initial = [
            float(comp.resting_potential_mV) for comp in self.morphology.compartments
        ]
        if initial_voltage_mV is not None:
            initial[self.morphology.soma_index] = float(initial_voltage_mV)
        voltage = torch.tensor(initial, device=device, dtype=dtype).expand(batch_size, -1).clone()
        adaptation = torch.full(
            (batch_size,), float(initial_adaptation_pA), device=device, dtype=dtype
        )
        return DendriticNeuronState(voltage, adaptation)

    def step(
        self,
        injected_current_pA: torch.Tensor,
        state: DendriticNeuronState,
        *,
        dt_ms: float,
        soma_substeps: int = 4,
    ) -> tuple[DendriticNeuronState, torch.Tensor]:
        if isinstance(dt_ms, bool) or not isinstance(dt_ms, (int, float)) or not math.isfinite(float(dt_ms)) or dt_ms <= 0:
            raise MorphologyError("dt_ms must be finite and positive")
        if dt_ms > self.max_stable_dt_ms:
            raise MorphologyError(
                f"dt_ms exceeds conservative dendritic stability limit {self.max_stable_dt_ms:.6g} ms"
            )
        if injected_current_pA.ndim != 2 or injected_current_pA.shape[1] != len(self.morphology.compartments):
            raise MorphologyError("injected_current_pA must have shape [batch, compartments]")
        if state.voltage_mV.shape != injected_current_pA.shape:
            raise MorphologyError("voltage state must match [batch, compartments]")
        if state.adaptation_pA.shape != (injected_current_pA.shape[0],):
            raise MorphologyError("adaptation state must match batch size")
        if state.voltage_mV.device != injected_current_pA.device or state.voltage_mV.dtype != injected_current_pA.dtype:
            raise MorphologyError("voltage state must match current device and dtype")
        if state.adaptation_pA.device != injected_current_pA.device or state.adaptation_pA.dtype != injected_current_pA.dtype:
            raise MorphologyError("adaptation state must match current device and dtype")
        if not torch.isfinite(injected_current_pA).all() or not torch.isfinite(state.voltage_mV).all() or not torch.isfinite(state.adaptation_pA).all():
            raise MorphologyError("currents and state must be finite")

        voltage = state.voltage_mV
        axial = torch.zeros_like(voltage)
        for left, right, conductance in self._edges:
            current_left = conductance * (voltage[:, right] - voltage[:, left])
            axial[:, left] = axial[:, left] + current_left
            axial[:, right] = axial[:, right] - current_left

        soma_index = self.morphology.soma_index
        soma_current = injected_current_pA[:, soma_index] + axial[:, soma_index]
        soma_state, spikes = self.soma.step(
            soma_current,
            AdExState(voltage[:, soma_index], state.adaptation_pA),
            dt_ms=float(dt_ms),
            substeps=soma_substeps,
        )

        capacitance = self._capacitance.to(device=voltage.device, dtype=voltage.dtype)
        leak = self._leak.to(device=voltage.device, dtype=voltage.dtype)
        rest = self._rest.to(device=voltage.device, dtype=voltage.dtype)
        dendritic_dv = (
            -leak * (voltage - rest) + axial + injected_current_pA
        ) / capacitance
        next_voltage = voltage + float(dt_ms) * dendritic_dv
        next_voltage[:, soma_index] = soma_state.voltage_mV
        return DendriticNeuronState(next_voltage, soma_state.adaptation_pA), spikes

    def simulate(
        self,
        injected_current_pA: torch.Tensor,
        *,
        dt_ms: float,
        initial_state: DendriticNeuronState | None = None,
        soma_substeps: int = 4,
    ) -> DendriticNeuronTrace:
        if injected_current_pA.ndim != 3 or injected_current_pA.shape[0] < 1:
            raise MorphologyError("injected_current_pA must have shape [time, batch, compartments]")
        state = initial_state or self.initial_state(
            injected_current_pA.shape[1],
            device=injected_current_pA.device,
            dtype=injected_current_pA.dtype,
        )
        voltages = []
        spikes = []
        adaptations = []
        for current in injected_current_pA.unbind(dim=0):
            state, emitted = self.step(
                current, state, dt_ms=dt_ms, soma_substeps=soma_substeps
            )
            voltages.append(state.voltage_mV)
            spikes.append(emitted)
            adaptations.append(state.adaptation_pA)
        return DendriticNeuronTrace(
            torch.stack(voltages),
            torch.stack(spikes),
            torch.stack(adaptations),
            state,
        )
