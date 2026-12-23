"""Adaptive exponential integrate-and-fire and conductance synapse baselines.

Explicit units: voltage=mV, current=pA, capacitance=pF,
conductance=nS, time=ms. These are engineering models until fitted
against versioned electrophysiology recordings.
"""
from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import nn


@dataclass(frozen=True)
class AdExParameters:
    capacitance_pF: float = 200.0
    leak_conductance_nS: float = 10.0
    resting_potential_mV: float = -65.0
    slope_factor_mV: float = 2.0
    exponential_threshold_mV: float = -50.0
    spike_cutoff_mV: float = 0.0
    reset_potential_mV: float = -65.0
    adaptation_coupling_nS: float = 2.0
    adaptation_time_constant_ms: float = 100.0
    spike_adaptation_pA: float = 20.0

    def __post_init__(self) -> None:
        positive = {
            "capacitance_pF": self.capacitance_pF,
            "leak_conductance_nS": self.leak_conductance_nS,
            "slope_factor_mV": self.slope_factor_mV,
            "adaptation_time_constant_ms": self.adaptation_time_constant_ms,
        }
        for name, value in positive.items():
            if value <= 0:
                raise ValueError(f"{name} must be positive")
        if self.adaptation_coupling_nS < 0 or self.spike_adaptation_pA < 0:
            raise ValueError("adaptation parameters cannot be negative")
        if self.spike_cutoff_mV <= self.reset_potential_mV:
            raise ValueError("spike_cutoff_mV must exceed reset_potential_mV")


@dataclass
class AdExState:
    voltage_mV: torch.Tensor
    adaptation_pA: torch.Tensor


@dataclass
class AdExTrace:
    voltage_mV: torch.Tensor
    spikes: torch.Tensor
    adaptation_pA: torch.Tensor
    final_state: AdExState


def _integrate_adex_step(
    current_pA: torch.Tensor,
    state: AdExState,
    p,
    *,
    dt_ms: float,
    synaptic_current_pA: torch.Tensor,
    substeps: int,
) -> tuple[AdExState, torch.Tensor]:
    """Shared scalar or broadcastable parameter Euler integration contract."""
    voltage = state.voltage_mV
    adaptation = state.adaptation_pA
    spiked = torch.zeros_like(current_pA, dtype=torch.bool)
    dt = dt_ms / substeps
    reset_voltage = (
        p.reset_potential_mV if torch.is_tensor(p.reset_potential_mV)
        else voltage.new_full((), p.reset_potential_mV)
    )

    for _ in range(substeps):
        exponent = torch.clamp(
            (voltage - p.exponential_threshold_mV) / p.slope_factor_mV,
            min=-50.0,
            max=20.0,
        )
        exponential_current = (
            p.leak_conductance_nS * p.slope_factor_mV * torch.exp(exponent)
        )
        dv = (
            -p.leak_conductance_nS * (voltage - p.resting_potential_mV)
            + exponential_current
            - adaptation
            + current_pA
            + synaptic_current_pA
        ) / p.capacitance_pF
        dw = (
            p.adaptation_coupling_nS * (voltage - p.resting_potential_mV)
            - adaptation
        ) / p.adaptation_time_constant_ms

        candidate_voltage = voltage + dt * dv
        adaptation = adaptation + dt * dw
        crossing = (~spiked) & (candidate_voltage >= p.spike_cutoff_mV)
        # Once a neuron spikes within this outer time step, hold it at reset
        # for the remaining numerical substeps. This prevents the reset
        # voltage from being integrated again before the next outer step.
        voltage = torch.where(
            spiked | crossing,
            reset_voltage,
            candidate_voltage,
        )
        adaptation = torch.where(
            crossing,
            adaptation + p.spike_adaptation_pA,
            adaptation,
        )
        spiked = spiked | crossing

    return AdExState(voltage, adaptation), spiked


class AdExNeuron(nn.Module):
    """Vectorized adaptive exponential integrate-and-fire neuron.

    The subthreshold equations are integrated with explicit Euler substeps.
    The exponential term is capped for numerical safety. A spike is emitted
    at spike_cutoff_mV, voltage is reset, and adaptation is incremented by b.
    Discrete spike events are not differentiable.
    """

    def __init__(self, parameters: AdExParameters | None = None) -> None:
        super().__init__()
        self.config = parameters or AdExParameters()

    def initial_state(
        self,
        batch_size: int,
        *,
        device: str | torch.device = "cpu",
        dtype: torch.dtype = torch.float32,
        initial_voltage_mV: float | None = None,
        initial_adaptation_pA: float = 0.0,
    ) -> AdExState:
        if batch_size < 1:
            raise ValueError("batch_size must be at least 1")
        voltage = (
            self.config.resting_potential_mV
            if initial_voltage_mV is None
            else float(initial_voltage_mV)
        )
        return AdExState(
            voltage_mV=torch.full((batch_size,), voltage, device=device, dtype=dtype),
            adaptation_pA=torch.full(
                (batch_size,), float(initial_adaptation_pA), device=device, dtype=dtype
            ),
        )

    def step(
        self,
        current_pA: torch.Tensor,
        state: AdExState,
        *,
        dt_ms: float,
        synaptic_current_pA: torch.Tensor | None = None,
        substeps: int = 4,
    ) -> tuple[AdExState, torch.Tensor]:
        if dt_ms <= 0:
            raise ValueError("dt_ms must be positive")
        if substeps < 1:
            raise ValueError("substeps must be at least 1")
        if current_pA.ndim != 1:
            raise ValueError("current_pA must have shape [batch]")
        if state.voltage_mV.shape != current_pA.shape:
            raise ValueError("voltage state must match current batch shape")
        if state.adaptation_pA.shape != current_pA.shape:
            raise ValueError("adaptation state must match current batch shape")
        for name, tensor in (
            ("voltage", state.voltage_mV),
            ("adaptation", state.adaptation_pA),
        ):
            if tensor.device != current_pA.device or tensor.dtype != current_pA.dtype:
                raise ValueError(f"{name} state must match current device and dtype")
        if synaptic_current_pA is None:
            synaptic_current_pA = torch.zeros_like(current_pA)
        if synaptic_current_pA.shape != current_pA.shape:
            raise ValueError("synaptic current must match current batch shape")
        if synaptic_current_pA.device != current_pA.device or synaptic_current_pA.dtype != current_pA.dtype:
            raise ValueError("synaptic current must match current device and dtype")

        return _integrate_adex_step(
            current_pA, state, self.config,
            dt_ms=dt_ms, synaptic_current_pA=synaptic_current_pA, substeps=substeps,
        )

    def simulate(
        self,
        current_pA: torch.Tensor,
        *,
        dt_ms: float,
        initial_state: AdExState | None = None,
        synaptic_current_pA: torch.Tensor | None = None,
        substeps: int = 4,
    ) -> AdExTrace:
        if current_pA.ndim not in (1, 2):
            raise ValueError("current_pA must have shape [time] or [time, batch]")
        if current_pA.shape[0] < 1:
            raise ValueError("current_pA must contain at least one time step")
        squeeze_batch = current_pA.ndim == 1
        currents = current_pA.unsqueeze(-1) if squeeze_batch else current_pA
        if synaptic_current_pA is None:
            synaptic = torch.zeros_like(currents)
        else:
            synaptic = synaptic_current_pA
            if squeeze_batch and synaptic.ndim == 1:
                synaptic = synaptic.unsqueeze(-1)
            if synaptic.shape != currents.shape:
                raise ValueError("synaptic current must match current trace shape")

        state = initial_state or self.initial_state(
            currents.shape[1], device=currents.device, dtype=currents.dtype
        )
        voltages: list[torch.Tensor] = []
        adaptations: list[torch.Tensor] = []
        spikes: list[torch.Tensor] = []
        for index, current in enumerate(currents.unbind(dim=0)):
            state, emitted = self.step(
                current,
                state,
                dt_ms=dt_ms,
                synaptic_current_pA=synaptic[index],
                substeps=substeps,
            )
            voltages.append(state.voltage_mV)
            adaptations.append(state.adaptation_pA)
            spikes.append(emitted)

        voltage_trace = torch.stack(voltages)
        adaptation_trace = torch.stack(adaptations)
        spike_trace = torch.stack(spikes)
        if squeeze_batch:
            voltage_trace = voltage_trace.squeeze(-1)
            adaptation_trace = adaptation_trace.squeeze(-1)
            spike_trace = spike_trace.squeeze(-1)
        return AdExTrace(voltage_trace, spike_trace, adaptation_trace, state)


@dataclass(frozen=True)
class ConductanceSynapseParameters:
    excitatory_reversal_mV: float = 0.0
    inhibitory_reversal_mV: float = -75.0
    excitatory_decay_ms: float = 5.0
    inhibitory_decay_ms: float = 10.0

    def __post_init__(self) -> None:
        if self.excitatory_decay_ms <= 0 or self.inhibitory_decay_ms <= 0:
            raise ValueError("synaptic decay time constants must be positive")


@dataclass
class ConductanceState:
    excitatory_nS: torch.Tensor
    inhibitory_nS: torch.Tensor


@dataclass
class SynapticCurrent:
    total_pA: torch.Tensor
    excitatory_pA: torch.Tensor
    inhibitory_pA: torch.Tensor
    state: ConductanceState


def _integrate_conductance_step(
    voltage_mV: torch.Tensor, state: ConductanceState,
    exc_events: torch.Tensor, inh_events: torch.Tensor,
    parameters: ConductanceSynapseParameters,
    decay_exc: torch.Tensor, decay_inh: torch.Tensor,
) -> SynapticCurrent:
    """Shared numerical kernel; callers own shape and value validation."""
    g_exc = state.excitatory_nS * decay_exc + exc_events
    g_inh = state.inhibitory_nS * decay_inh + inh_events
    exc_current = g_exc * (parameters.excitatory_reversal_mV - voltage_mV)
    inh_current = g_inh * (parameters.inhibitory_reversal_mV - voltage_mV)
    return SynapticCurrent(exc_current + inh_current, exc_current, inh_current,
                           ConductanceState(g_exc, g_inh))


class ConductanceSynapses(nn.Module):
    """First-order excitatory/inhibitory conductance state.

    Event tensors are non-negative conductance increments in nS. Conductances
    decay exponentially, and current follows g * (E_rev - V), where nS*mV=pA.
    This is a point-neuron synapse model without receptor kinetics, delays,
    release stochasticity, or short-term plasticity.
    """

    def __init__(
        self, parameters: ConductanceSynapseParameters | None = None
    ) -> None:
        super().__init__()
        self.config = parameters or ConductanceSynapseParameters()

    def initial_state(
        self,
        batch_size: int,
        *,
        device: str | torch.device = "cpu",
        dtype: torch.dtype = torch.float32,
    ) -> ConductanceState:
        if batch_size < 1:
            raise ValueError("batch_size must be at least 1")
        zeros = torch.zeros(batch_size, device=device, dtype=dtype)
        return ConductanceState(zeros.clone(), zeros)

    def step(
        self,
        voltage_mV: torch.Tensor,
        state: ConductanceState,
        *,
        dt_ms: float,
        excitatory_events_nS: torch.Tensor | None = None,
        inhibitory_events_nS: torch.Tensor | None = None,
    ) -> SynapticCurrent:
        if dt_ms <= 0:
            raise ValueError("dt_ms must be positive")
        if voltage_mV.ndim != 1:
            raise ValueError("voltage_mV must have shape [batch]")
        for name, tensor in (
            ("excitatory state", state.excitatory_nS),
            ("inhibitory state", state.inhibitory_nS),
        ):
            if tensor.shape != voltage_mV.shape:
                raise ValueError(f"{name} must match voltage batch shape")
            if tensor.device != voltage_mV.device or tensor.dtype != voltage_mV.dtype:
                raise ValueError(f"{name} must match voltage device and dtype")

        def event_or_zero(value: torch.Tensor | None, name: str) -> torch.Tensor:
            result = torch.zeros_like(voltage_mV) if value is None else value
            if result.shape != voltage_mV.shape:
                raise ValueError(f"{name} must match voltage batch shape")
            if result.device != voltage_mV.device or result.dtype != voltage_mV.dtype:
                raise ValueError(f"{name} must match voltage device and dtype")
            if torch.any(result < 0):
                raise ValueError(f"{name} must be non-negative")
            return result

        p = self.config
        exc_events = event_or_zero(excitatory_events_nS, "excitatory events")
        inh_events = event_or_zero(inhibitory_events_nS, "inhibitory events")
        return _integrate_conductance_step(
            voltage_mV, state, exc_events, inh_events, p,
            torch.exp(voltage_mV.new_tensor(-dt_ms / p.excitatory_decay_ms)),
            torch.exp(voltage_mV.new_tensor(-dt_ms / p.inhibitory_decay_ms)),
        )
