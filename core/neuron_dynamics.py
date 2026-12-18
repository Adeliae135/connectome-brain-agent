"""Single-compartment leaky integrate-and-fire neuron dynamics.

Units are explicit: voltage=mV, current=pA, capacitance=pF,
conductance=nS, and time=ms. This is an engineering baseline, not a
cell-specific fit or a claim of full biological fidelity.
"""
from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import nn


@dataclass(frozen=True)
class LIFParameters:
    capacitance_pF: float = 200.0
    leak_conductance_nS: float = 10.0
    resting_potential_mV: float = -65.0
    reset_potential_mV: float = -65.0
    threshold_potential_mV: float = -50.0
    refractory_period_ms: float = 2.0

    def __post_init__(self) -> None:
        if self.capacitance_pF <= 0:
            raise ValueError("capacitance_pF must be positive")
        if self.leak_conductance_nS <= 0:
            raise ValueError("leak_conductance_nS must be positive")
        if self.refractory_period_ms < 0:
            raise ValueError("refractory_period_ms cannot be negative")
        if self.threshold_potential_mV <= self.reset_potential_mV:
            raise ValueError("threshold_potential_mV must exceed reset_potential_mV")


@dataclass
class LIFState:
    voltage_mV: torch.Tensor
    refractory_remaining_ms: torch.Tensor


@dataclass
class LIFTrace:
    voltage_mV: torch.Tensor
    spikes: torch.Tensor
    final_state: LIFState


class LIFNeuron(nn.Module):
    """Vectorized current-based LIF neuron with exact passive membrane update.

    The passive membrane equation is integrated analytically for a constant
    input current over each time step:
        V(t+dt) = V_inf + (V(t)-V_inf) * exp(-dt/tau)
        tau = C/g_L, V_inf = E_L + I/g_L

    Threshold/reset is discrete. Spike outputs are boolean and are not
    differentiable; use a separately validated surrogate-gradient model if
    gradient-based training through spike events is required.
    """

    def __init__(self, parameters: LIFParameters | None = None) -> None:
        super().__init__()
        self.config = parameters or LIFParameters()

    def initial_state(
        self,
        batch_size: int,
        *,
        device: str | torch.device = "cpu",
        dtype: torch.dtype = torch.float32,
        initial_voltage_mV: float | None = None,
    ) -> LIFState:
        if batch_size < 1:
            raise ValueError("batch_size must be at least 1")
        voltage = (
            self.config.resting_potential_mV
            if initial_voltage_mV is None
            else float(initial_voltage_mV)
        )
        return LIFState(
            voltage_mV=torch.full((batch_size,), voltage, device=device, dtype=dtype),
            refractory_remaining_ms=torch.zeros(batch_size, device=device, dtype=dtype),
        )

    def step(
        self,
        current_pA: torch.Tensor,
        state: LIFState,
        *,
        dt_ms: float,
    ) -> tuple[LIFState, torch.Tensor]:
        if dt_ms <= 0:
            raise ValueError("dt_ms must be positive")
        if current_pA.ndim != 1:
            raise ValueError("current_pA must have shape [batch]")
        if state.voltage_mV.shape != current_pA.shape:
            raise ValueError("current and voltage batch shapes must match")
        if state.refractory_remaining_ms.shape != current_pA.shape:
            raise ValueError("refractory state must match current batch shape")
        if state.voltage_mV.device != current_pA.device:
            raise ValueError("current and voltage must be on the same device")
        if state.voltage_mV.dtype != current_pA.dtype:
            raise ValueError("current and voltage must have the same dtype")
        if state.refractory_remaining_ms.device != current_pA.device:
            raise ValueError("refractory state and current must be on the same device")
        if state.refractory_remaining_ms.dtype != current_pA.dtype:
            raise ValueError("refractory state and current must have the same dtype")

        p = self.config
        remaining = state.refractory_remaining_ms
        still_refractory = remaining > dt_ms
        # If refractoriness ends inside this time step, integrate only the
        # remaining active fraction rather than extending the refractory period.
        active_dt = torch.where(
            remaining > 0,
            torch.clamp(dt_ms - remaining, min=0.0),
            current_pA.new_full((), dt_ms),
        )
        tau_ms = p.capacitance_pF / p.leak_conductance_nS
        steady_voltage = p.resting_potential_mV + current_pA / p.leak_conductance_nS
        decay = torch.exp(-active_dt / tau_ms)
        integrated_voltage = steady_voltage + (
            state.voltage_mV - steady_voltage
        ) * decay

        voltage_before_threshold = torch.where(
            still_refractory,
            current_pA.new_full((), p.reset_potential_mV),
            integrated_voltage,
        )
        spikes = (~still_refractory) & (
            voltage_before_threshold >= p.threshold_potential_mV
        )
        next_voltage = torch.where(
            spikes,
            current_pA.new_full((), p.reset_potential_mV),
            voltage_before_threshold,
        )
        elapsed_refractory = torch.clamp(remaining - dt_ms, min=0.0)
        next_refractory = torch.where(
            spikes,
            current_pA.new_full((), p.refractory_period_ms),
            elapsed_refractory,
        )
        return LIFState(next_voltage, next_refractory), spikes

    def simulate(
        self,
        current_pA: torch.Tensor,
        *,
        dt_ms: float,
        initial_state: LIFState | None = None,
    ) -> LIFTrace:
        """Simulate current with shape [time] or [time, batch]."""
        if current_pA.ndim not in (1, 2):
            raise ValueError("current_pA must have shape [time] or [time, batch]")
        if current_pA.shape[0] < 1:
            raise ValueError("current_pA must contain at least one time step")
        squeeze_batch = current_pA.ndim == 1
        currents = current_pA.unsqueeze(-1) if squeeze_batch else current_pA
        batch_size = currents.shape[1]
        state = initial_state or self.initial_state(
            batch_size, device=currents.device, dtype=currents.dtype
        )
        voltages: list[torch.Tensor] = []
        spike_steps: list[torch.Tensor] = []
        for current in currents.unbind(dim=0):
            state, spikes = self.step(current, state, dt_ms=dt_ms)
            voltages.append(state.voltage_mV)
            spike_steps.append(spikes)
        voltage_trace = torch.stack(voltages, dim=0)
        spike_trace = torch.stack(spike_steps, dim=0)
        if squeeze_batch:
            voltage_trace = voltage_trace.squeeze(-1)
            spike_trace = spike_trace.squeeze(-1)
        return LIFTrace(voltage_trace, spike_trace, state)
